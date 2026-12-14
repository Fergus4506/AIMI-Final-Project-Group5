"""Report Stage 6.5 validation metrics after the caller checks the seal."""
import csv
from pathlib import Path

import numpy as np

from stage63_eval import (
    BUDGETS, METRICS, N_VAL, SEEDS, STAGE61_REPORT, compare_archive, confusion_rows,
    from_predictions, gate, historical_full, historical_predictions, paired, require,
    write_csv,
)
from stage64_eval import VALIDATION_SUPPORT, score_matrix, summarize

HEADS = ("C-Match", "C-CAB", "C-Class", "C-Mean", "D-Count")
ARMS = ("F", "E", "W", "EW")
METHODS = tuple(f"{head}_{arm}" for head in HEADS for arm in ARMS)
HISTORICAL = ("A0", "A1", "C3")
ARM_PAIRS = (("E", "F"), ("W", "F"), ("EW", "E"), ("EW", "W"), ("EW", "F"))
CONTRASTS = (
    *((f"{head}_{arm}", f"{head}_{reference}") for head in HEADS for arm, reference in ARM_PAIRS),
    *(("C-Match_E", reference) for reference in HISTORICAL),
)
PP_FIELDS = (*METRICS, *(f"precision{i}" for i in range(5)))
INTERACTION_RATES = (*PP_FIELDS, "ce_delta")
INTERACTION_COUNTS = ("delta_hits", "delta_DR3_hits", "DR2_to_DR3_delta", "DR3_to_DR2_delta")


def validate(y, ids, values):
    require(y.shape == (N_VAL,) and np.issubdtype(y.dtype, np.integer)
            and ((y >= 0) & (y <= 4)).all(), "Invalid validation grades")
    require(np.array_equal(np.bincount(y, minlength=5), VALIDATION_SUPPORT),
            "Unexpected validation grade counts")
    require(ids.shape == (N_VAL,) and len(set(ids)) == N_VAL, "Invalid validation IDs")
    require(set(values) == {(budget, seed) for budget in BUDGETS for seed in SEEDS},
            "Invalid budget/seed coverage")
    for (budget, seed), group in values.items():
        require(set(group) == set(METHODS), f"Invalid method matrix for {budget}/{seed}")
        for method, prob in group.items():
            require(prob.shape == (N_VAL, 5) and np.issubdtype(prob.dtype, np.floating)
                    and np.isfinite(prob).all() and (prob >= 0).all()
                    and np.allclose(prob.sum(axis=1), 1, rtol=0, atol=1e-6),
                    f"Invalid probabilities for {budget}/{seed}/{method}")


def average_ce(records):
    return float(np.mean([row["ce"] for row in records])) if records[0]["ce"] != "" else ""


def evaluate(y, ids, values, out, *, verify_results=None):
    """Write aggregate CSVs from aligned, replay-verified predictions and unsealed truth."""
    y, ids, out = np.asarray(y), np.asarray(ids), Path(out)
    validate(y, ids, values)
    support = np.asarray(VALIDATION_SUPPORT)
    full_matrix, full = historical_full(support)
    full = {**full, **score_matrix(full_matrix), "source": "Stage 4 selected full-label LP"}
    with STAGE61_REPORT.open(encoding="utf-8-sig", newline="") as handle:
        archive = {(int(row["budget"]), int(row["seed"]), row["method"]): row
                   for row in csv.DictReader(handle)}
    seeds, summaries, pairs, gates, interactions, decisions = ([] for _ in range(6))
    history = {}
    confusion = confusion_rows({"budget": "", "seed": "", "method": "Full LP"}, full_matrix)
    for budget in BUDGETS:
        by_method = {method: [] for method in (*METHODS, *HISTORICAL)}
        by_pair = {contrast: [] for contrast in CONTRASTS}
        for seed in SEEDS:
            group = values[budget, seed]
            archived = historical_predictions(budget, seed, y, ids)
            history[budget, seed] = {method: archived[method] for method in HISTORICAL}
            labels = {**history[budget, seed],
                      **{method: prob.argmax(axis=1) for method, prob in group.items()}}
            for method, pred in labels.items():
                matrix = from_predictions(y, pred)
                require(np.array_equal(matrix.sum(axis=1), support), "Validation confusion support differs")
                stats = score_matrix(matrix)
                ce = ""
                source = "Stage 6.5 validation"
                if method in HISTORICAL:
                    compare_archive(stats, archive[budget, seed, method])
                    source = "Stage 6.1 archived selection" if method == "C3" else "Stage 6 archived selection"
                else:
                    truth_prob = group[method][np.arange(N_VAL), y].astype(np.float64)
                    ce = float(-np.log(np.maximum(truth_prob, 1e-12)).mean())
                tags = {"budget": budget, "seed": seed, "method": method}
                row = {**tags, "source": source, **stats, "ce": ce}
                seeds.append(row)
                by_method[method].append(row)
                confusion.extend(confusion_rows(tags, matrix))
            for method, reference in CONTRASTS:
                a, b = by_method[method][-1], by_method[reference][-1]
                delta, _ = paired(y, labels[method], labels[reference], a, b)
                require(delta["disagreements"] == delta["saved"] + delta["harmed"] + delta["wrong_to_wrong"],
                        "Paired disagreement count mismatch")
                row = {"budget": budget, "seed": seed, "method": method, "reference": reference, **delta,
                       **{key: (a[key] - b[key]) * 100 for key in PP_FIELDS if key not in METRICS},
                       "ce_delta": a["ce"] - b["ce"] if b["ce"] != "" else "",
                       **{f"{key}_delta": a[key] - b[key] for key in ("DR2_to_DR3", "DR3_to_DR2")}}
                pairs.append(row)
                by_pair[method, reference].append(row)

        budget_summary = {}
        for method, records in by_method.items():
            summary = {**summarize(budget, method, records), "source": records[0]["source"],
                       "ce": average_ce(records)}
            summary["full_LP_macro_f1_gap_pp"] = 100 * (full["macro_f1"] - summary["macro_f1"])
            summary["full_LP_DR3_recall_gap_pp"] = 100 * (full["recall3"] - summary["recall3"])
            summaries.append(summary)
            budget_summary[method] = summary

        budget_gates = {}
        for (method, reference), records in by_pair.items():
            summary = budget_summary[method]
            result = gate(budget, reference, records, summary["hits"],
                          summary["zero_recall"].split(",") if summary["zero_recall"] else [])
            row = {"method": method, **result}
            gates.append(row)
            budget_gates[method, reference] = row["stable_win"]
        for head in HEADS:
            rows = []
            for seed, early, fixed in zip(SEEDS, by_pair[f"{head}_EW", f"{head}_E"],
                                           by_pair[f"{head}_W", f"{head}_F"], strict=True):
                rows.append({"budget": budget, "seed": seed, "method": head,
                             **{key: early[key] - fixed[key] for key in (*INTERACTION_RATES, *INTERACTION_COUNTS)}})
            interactions.extend(rows)
            interactions.append({
                "budget": budget, "seed": "", "method": head,
                **{key: float(np.mean([row[key] for row in rows])) for key in INTERACTION_RATES},
                **{key: sum(row[key] for row in rows) for key in INTERACTION_COUNTS},
            })
        decisions.append({
            "budget": budget, "analysis_role": "primary" if budget == 10 else "feasibility",
            "C_Match_E_vs_F": budget_gates["C-Match_E", "C-Match_F"],
            **{f"C_Match_E_vs_{ref}": budget_gates["C-Match_E", ref] for ref in HISTORICAL},
            "W_vs_F_stable_heads": ",".join(head for head in HEADS if budget_gates[f"{head}_W", f"{head}_F"]),
            "EW_vs_E_stable_heads": ",".join(head for head in HEADS if budget_gates[f"{head}_EW", f"{head}_E"]),
            "fallback_method": "A0" if budget == 10 else "A1",
            "C_Match_E_matches_full_LP_accuracy": budget_summary["C-Match_E"]["matches_full_LP_accuracy"],
        })
    for filename, rows in (
        ("seeds", seeds), ("summary", summaries), ("confusion", confusion), ("paired_pp", pairs),
        ("gates", gates), ("interaction", interactions), ("decisions", decisions),
        ("historical_full", [full]),
    ):
        write_csv(out / f"{filename}.csv", rows)
    if verify_results is not None:
        verify_results(out=out, y=y, values=values, history=history)
    return decisions
