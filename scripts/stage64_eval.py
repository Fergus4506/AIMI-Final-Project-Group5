"""Recompute Stage 6.4 validation reports from the verified, sealed run."""
import csv
from pathlib import Path

import numpy as np

from stage63_eval import (
    BUDGETS, FULL_HITS, HISTORICAL, METRICS, N_VAL, SEEDS, STAGE61_REPORT,
    compare_archive, confusion_rows, from_predictions, gate, historical_full,
    historical_predictions, measure, paired, require, write_csv,
)

A = ("C0", "D0-W", "A-Acc", "A-F1", "A-Safe", "A-g0", "A-g25", "A-g50", "A-g75", "A-g100")
B = ("B-Base", "B-G", "B-C", "B-GC", "B-Drop")
C = ("C-Global", "C-Mean", "C-Shared", "C-Match", "C-Class", "C-CAB")
D = ("D-Count", "D-Half", "D-Mean", "D-Reverse", "D-Rotate")
D_MECHANISM = ("C-Shared", "C-Class", "D-Half", "D-Mean", "D-Reverse", "D-Rotate")
D_REQUIRED = ("A0", "C0", "A1", "C3", "A-Safe")
VALIDATION_SUPPORT = (216, 40, 111, 21, 33)
RATE_FIELDS = (*METRICS, *(f"precision{i}" for i in range(5)), "grade_mae")
COUNT_FIELDS = (
    "hits", "DR3_hits", "DR3_support", "DR2_to_DR3", "DR3_to_DR2",
    "errors_two_or_more_grades", *(f"predicted{i}" for i in range(5)),
)
HYPOTHESIS = (
    ("A-Safe", "C0"), ("A-Safe", "D0-W"), ("A-Safe", "A-Acc"),
    ("A-F1", "A-Acc"),
    ("B-GC", "B-G"), ("B-C", "B-Base"), ("B-GC", "B-C"), ("B-Drop", "B-GC"),
    ("C-Mean", "C-Global"),
    ("C-Class", "C-Mean"), ("C-Class", "C-Shared"), ("C-Class", "C-Match"),
    ("C-CAB", "C-Global"), ("C-CAB", "C-Mean"), ("C-CAB", "C-Class"),
    ("D-Count", "C4"), ("D-Count", "B-Drop"), ("D-Count", "C-CAB"),
    *(("D-Count", name) for name in (*D_MECHANISM, *D_REQUIRED)),
)


def score_matrix(matrix):
    counts = matrix.sum(axis=0)
    precision = np.divide(matrix.diagonal(), counts, out=np.zeros(5), where=counts > 0)
    return {
        **measure(matrix),
        **{f"precision{i}": float(value) for i, value in enumerate(precision)},
        **{f"predicted{i}": int(value) for i, value in enumerate(counts)},
    }


def rank_diagnostics(y, prob):
    """Use descending probability and ascending grade to break ties."""
    order = np.argsort(-prob, axis=1, kind="stable")
    rank = np.argmax(order == y[:, None], axis=1)
    rows = np.arange(len(y))
    margin = prob[rows, order[:, 0]] - prob[rows, order[:, 1]]
    by_grade = []
    for grade in range(5):
        selected = y == grade
        support = int(selected.sum())
        first = int((selected & (rank == 0)).sum())
        second = int((selected & (rank == 1)).sum())
        by_grade.append({
            "grade": grade, "support": support, "rank1": first, "rank2": second,
            "rank3_to_5": support - first - second,
            "top2_coverage": (first + second) / support if support else "",
            "mean_top2_gap": float(margin[selected].mean()) if support else "",
            "median_top2_gap": float(np.median(margin[selected])) if support else "",
        })
    changed = (order[:, 0] == 2) & (order[:, 1] == 3)
    rescued = int((changed & (y == 3)).sum())
    harmed = int((changed & (y == 2)).sum())
    counterfactual = {
        "eligible": int(changed.sum()), "DR3_rescued": rescued, "DR2_harmed": harmed,
        "wrong_to_wrong": int(changed.sum()) - rescued - harmed,
        "delta_hits": rescued - harmed,
    }
    return by_grade, counterfactual


def validate(y, ids, predictions):
    require(y.shape == (N_VAL,) and np.issubdtype(y.dtype, np.integer)
            and ((y >= 0) & (y <= 4)).all(), "Invalid validation grades")
    require(np.array_equal(np.bincount(y, minlength=5), VALIDATION_SUPPORT),
            "Unexpected validation grade counts")
    require(ids.shape == (N_VAL,) and len(set(ids)) == N_VAL, "Invalid validation IDs")
    require(set(predictions) == {(budget, seed) for budget in BUDGETS for seed in SEEDS},
            "Invalid budget/seed coverage")
    methods = set(predictions[BUDGETS[0], SEEDS[0]])
    require(any(methods == set((*A, *C, *optional)) for optional in ((), B, D, (*B, *D))),
            "Invalid validation method matrix")
    for (budget, seed), group in predictions.items():
        require(set(group) == methods, f"Inconsistent validation method matrix for {budget}/{seed}")
        for method, prob in group.items():
            require(prob.shape == (N_VAL, 5) and np.isfinite(prob).all() and (prob >= 0).all()
                    and np.allclose(prob.sum(axis=1), 1, rtol=0, atol=1e-6),
                    f"Invalid probabilities for {budget}/{seed}/{method}")
    return tuple(method for method in (*A, *B, *C, *D) if method in methods)


def summarize(budget, method, records):
    hits = sum(row["hits"] for row in records)
    total = len(SEEDS) * N_VAL
    full_gap = len(SEEDS) * FULL_HITS - hits
    return {
        "budget": budget, "method": method,
        **{key: float(np.mean([row[key] for row in records])) for key in RATE_FIELDS},
        **{key: sum(row[key] for row in records) for key in COUNT_FIELDS},
        "prediction_count": total,
        "zero_recall": ",".join(f"{row['seed']}/DR{i}" for row in records
                                for i in range(5) if row[f"recall{i}"] == 0),
        "full_LP_gap_hits": full_gap, "full_LP_gap_pp": 100 * full_gap / total,
        "matches_full_LP_accuracy": full_gap <= 0,
    }


def decisions_for(budget, gates):
    def passes(candidate, reference):
        return gates[candidate, reference]["stable_win"]

    cab = [f"{name}/{ref}" for name, ref in (("B-GC", "B-G"), ("B-C", "B-Base"))
           if (name, ref) in gates and passes(name, ref)]
    d_present = ("D-Count", "A-Safe") in gates
    failed_d_mechanism = [ref for ref in D_MECHANISM if d_present and not passes("D-Count", ref)]
    failed_d_required = [ref for ref in D_REQUIRED if d_present and not passes("D-Count", ref)]
    return {
        "budget": budget, "analysis_role": "primary" if budget == 10 else "feasibility",
        "A_Safe_vs_C0": passes("A-Safe", "C0"),
        "A_Safe_vs_D0_W": passes("A-Safe", "D0-W"),
        "A_Safe_vs_A_Acc": passes("A-Safe", "A-Acc"),
        "B_status": "evaluated" if ("B-GC", "B-G") in gates else "excluded",
        "CAB_passing_contrasts": ",".join(cab),
        "CAB_passes_both_contrasts": len(cab) == 2,
        "extra_spatial_features_gate": passes("C-Mean", "C-Global"),
        "class_attention_gate": all(passes("C-Class", ref) for ref in ("C-Mean", "C-Shared", "C-Match")),
        "D_status": "evaluated" if d_present else "excluded",
        "D_failed_mechanism_controls": ",".join(failed_d_mechanism),
        "D_failed_required_controls": ",".join(failed_d_required),
        "D_mechanism_gate": d_present and not failed_d_mechanism,
        "D_candidate_gate": d_present and not (failed_d_mechanism or failed_d_required),
        "fallback_method": "A0" if budget == 10 else "A1",
    }


def evaluate(y, ids, predictions, out):
    """Write ID-free reports after the caller verifies scope, seal and model replay."""
    y, ids = np.asarray(y), np.asarray(ids)
    methods = validate(y, ids, predictions)
    out = Path(out)
    support = np.array(VALIDATION_SUPPORT)
    full_matrix, full_source = historical_full(support)
    full = {**full_source, **score_matrix(full_matrix), "source": "Stage 4 selected full-label LP"}
    with STAGE61_REPORT.open(encoding="utf-8-sig", newline="") as handle:
        archived_metrics = {(int(row["budget"]), int(row["seed"]), row["method"]): row
                            for row in csv.DictReader(handle)}
    seed_rows, summaries, confusion, rank_rows, counterfactuals, pairs, gates, decisions = (
        [] for _ in range(8)
    )
    confusion.extend(confusion_rows({"budget": "", "seed": "", "method": "Full LP"}, full_matrix))
    for budget in BUDGETS:
        by_method = {method: [] for method in (*methods, *HISTORICAL)}
        by_pair = {key: [] for key in HYPOTHESIS if all(name in by_method for name in key)}
        for seed in SEEDS:
            group = predictions[budget, seed]
            historical = historical_predictions(budget, seed, y, ids)
            labels = {**historical, **{method: group[method].argmax(axis=1) for method in methods}}
            require(np.array_equal(labels["C0"], historical["C0"]), "C0 validation replay differs")
            for method, pred in labels.items():
                matrix = from_predictions(y, pred)
                require(np.array_equal(matrix.sum(axis=1), support), "Validation confusion support differs")
                stats = score_matrix(matrix)
                source = "Stage 6.4 validation"
                if method in (*HISTORICAL, "C0"):
                    compare_archive(stats, archived_metrics[budget, seed, method])
                if method in HISTORICAL:
                    source = ("Stage 6 archived selection" if method in ("A0", "A1")
                              else "Stage 6.1 archived selection")
                tags = {"budget": budget, "seed": seed, "method": method}
                row = {**tags, "source": source, **stats}
                if method in methods:
                    ranks, counterfactual = rank_diagnostics(y, group[method])
                    require(all(rank["rank1"] == matrix[i, i] for i, rank in enumerate(ranks)),
                            "Ranking and confusion diagonal differ")
                    row["DR3_top2_coverage"] = ranks[3]["top2_coverage"]
                    rank_rows.extend({**tags, **rank} for rank in ranks)
                    counterfactuals.append({**tags, **counterfactual})
                else:
                    row["DR3_top2_coverage"] = ""
                by_method[method].append(row)
                seed_rows.append(row)
                confusion.extend(confusion_rows(tags, matrix))
            for candidate, reference in by_pair:
                delta, _ = paired(y, labels[candidate], labels[reference],
                                  by_method[candidate][-1], by_method[reference][-1])
                row = {"budget": budget, "seed": seed, "method": candidate, "reference": reference, **delta}
                by_pair[candidate, reference].append(row)
                pairs.append(row)
        budget_summary = {}
        for method, records in by_method.items():
            row = summarize(budget, method, records)
            row["source"] = records[0]["source"]
            row["DR3_top2_coverage"] = (float(np.mean([r["DR3_top2_coverage"] for r in records]))
                                       if method in methods else "")
            budget_summary[method] = row
            summaries.append(row)
        budget_gates = {}
        for (candidate, reference), records in by_pair.items():
            summary = budget_summary[candidate]
            result = gate(budget, reference, records, summary["hits"],
                          summary["zero_recall"].split(",") if summary["zero_recall"] else [])
            row = {"method": candidate, **result}
            budget_gates[candidate, reference] = row
            gates.append(row)
        decisions.append(decisions_for(budget, budget_gates))

    for filename, rows in (
        ("seeds", seed_rows), ("summary", summaries), ("confusion", confusion),
        ("rank", rank_rows), ("DR2_DR3_counterfactual", counterfactuals),
        ("paired_pp", pairs), ("gates", gates), ("decisions", decisions),
        ("historical_full", [full]),
    ):
        write_csv(out / f"{filename}.csv", rows)
    return decisions
