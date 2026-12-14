"""Report Stage 6.3 validation results after the caller checks the seal."""
import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "artifacts/aptos_lp"
STAGE61 = BASE / "stage6_1/run01"
STAGE61_REPORT = ROOT / "reports/aptos_linear_probe/stage6_1/run01/seeds.csv"
SEEDS = (17, 42, 2026)
BUDGETS = (10, 40)
METHODS = ("C0", "D0-W", "D1", "D2", "P", "D3a", "D3b", "D3c", "D4", "D5", "D6-R", "D6")
HISTORICAL = ("A0", "A1", "C3", "C4")
REQUIRED = ("A0", "C0", "A1", "C3")
MECHANISMS = {
    "fusion_over_single_models_and_partial_sharing": ("D1", "D2", "P"),
    "fusion_over_simple_weighting": ("D3a", "D3b", "D3c"),
    "weaker_side": ("D4",),
    "sample_size_shrinkage": ("D5",),
    "boundary_weight_assignment": ("D6-R",),
    "beyond_class_weighting": ("D0-W",),
}
METRICS = ("accuracy", "macro_f1", *(f"recall{i}" for i in range(5)))
N_VAL = 421
FULL_HITS = 351


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write_csv(path, records, fields=None):
    with path.open("x", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields or list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def measure(matrix):
    hits = matrix.diagonal()
    support = matrix.sum(axis=1)
    f1_denom = support + matrix.sum(axis=0)
    f1 = np.divide(2 * hits, f1_denom, out=np.zeros(5), where=f1_denom > 0)
    distance = np.abs(np.arange(5)[:, None] - np.arange(5))
    return {
        "accuracy": float(hits.sum() / N_VAL),
        "macro_f1": float(f1.mean()),
        **{f"recall{i}": float(hits[i] / support[i]) for i in range(5)},
        "hits": int(hits.sum()),
        "DR3_hits": int(hits[3]),
        "DR3_support": int(support[3]),
        "DR2_to_DR3": int(matrix[2, 3]),
        "DR3_to_DR2": int(matrix[3, 2]),
        "errors_two_or_more_grades": int(matrix[distance >= 2].sum()),
        "grade_mae": float((matrix * distance).sum() / N_VAL),
    }


def from_predictions(y, pred):
    require(pred.shape == (N_VAL,) and np.issubdtype(pred.dtype, np.integer)
            and ((pred >= 0) & (pred <= 4)).all(), "Invalid archived class predictions")
    return np.bincount(5 * y + pred, minlength=25).reshape(5, 5)


def compare_archive(record, archive):
    np.testing.assert_allclose(
        [record[key] for key in METRICS],
        [float(archive[key]) for key in METRICS], rtol=0, atol=1e-6,
    )
    for key in ("hits", "DR3_hits"):
        if key in archive:
            require(record[key] == int(archive[key]), f"Archived {key} mismatch")


def historical_predictions(budget, seed, y, ids):
    preds = {}
    for method in ("A0", "A1"):
        directory = BASE / "stage6/run01/eval/main"
        with np.load(directory / f"{method}_{budget}_{seed}_predictions.npz", allow_pickle=False) as arr:
            require(np.array_equal(arr["image_ids"], ids), f"{method} archived ID order differs")
            require(np.array_equal(arr["truth"], y), f"{method} archived truth differs")
            preds[method] = arr["pred"]
    directory = STAGE61 / str(budget) / str(seed)
    with np.load(directory / "data.npz", allow_pickle=False) as arr:
        require(np.array_equal(arr["ids"][-N_VAL:], ids), "Stage 6.1 archived ID order differs")
    with np.load(directory / "pred.npz", allow_pickle=False) as arr:
        for method in ("C0", "C3", "C4"):
            preds[method] = arr[method]
    return preds


def historical_full(support):
    archive = read_json(BASE / "stage4/baseline/run04/metrics.json")["runs"]["train.csv"]
    best = next(row for row in archive["candidates"] if row["C"] == archive["selected_C"])
    matrix = np.asarray(best["confusion_matrix"], dtype=int)
    require(matrix.shape == (5, 5) and (matrix >= 0).all()
            and np.array_equal(matrix.sum(axis=1), support), "Full LP confusion matrix differs")
    record = measure(matrix)
    compare_archive(record, {**best, **{f"recall{i}": best["recall"][i] for i in range(5)}})
    require(record["hits"] == FULL_HITS, "Full LP threshold differs")
    return matrix, {"method": "Full LP", "selected_C": best["C"], **record,
                    "sample_pairing": "unavailable: archived aggregate metrics only"}


def confusion_rows(tags, matrix):
    return [
        {**tags, "truth": grade, **{f"pred{i}": int(count) for i, count in enumerate(row)}}
        for grade, row in enumerate(matrix)
    ]


def paired(y, candidate, reference, a, b):
    changed = candidate != reference
    saved = (candidate == y) & (reference != y)
    harmed = (candidate != y) & (reference == y)
    wrong_to_wrong = changed & ~saved & ~harmed
    require(a["hits"] - b["hits"] == int(saved.sum()) - int(harmed.sum()), "Paired count mismatch")
    return {
        **{key: (a[key] - b[key]) * 100 for key in METRICS},
        "delta_hits": a["hits"] - b["hits"],
        "delta_DR3_hits": a["DR3_hits"] - b["DR3_hits"],
        "DR2_new_errors": int((harmed & (y == 2)).sum()),
        "DR2_rescued": int((saved & (y == 2)).sum()),
        "saved": int(saved.sum()),
        "harmed": int(harmed.sum()),
        "wrong_to_wrong": int(wrong_to_wrong.sum()),
        "disagreements": int(changed.sum()),
        "sample_pairing": "aligned",
    }, np.flatnonzero(changed)


def gate(budget, reference, pairs, hits, zero_recall):
    delta_hits = sum(row["delta_hits"] for row in pairs)
    wins = [row["seed"] for row in pairs if row["delta_hits"] > 0]
    f1_pp = float(np.mean([row["macro_f1"] for row in pairs]))
    margin_ok = 100 * delta_hits >= len(SEEDS) * N_VAL
    exception = reference == "A0" and not margin_ok and hits >= len(SEEDS) * FULL_HITS and delta_hits > 0
    f1_ok = f1_pp >= -1
    return {
        "budget": budget, "reference": reference,
        "delta_hits": delta_hits,
        "accuracy_pp": 100 * delta_hits / (len(SEEDS) * N_VAL),
        "macro_f1_pp": f1_pp,
        "winning_seeds": ",".join(map(str, wins)),
        "nonwinning_seeds": ",".join(str(seed) for seed in SEEDS if seed not in wins),
        "wins": len(wins),
        "accuracy_margin_ok": margin_ok,
        "A0_exception_used": exception,
        "wins_ok": len(wins) >= 2,
        "macro_f1_ok": f1_ok,
        "all_recall_positive": not zero_recall,
        "zero_recall": ",".join(zero_recall),
        "identical_predictions": all(row["disagreements"] == 0 for row in pairs),
        "stable_win": (margin_ok or exception) and len(wins) >= 2 and f1_ok and not zero_recall,
    }


def evaluate(y, predictions, out):
    """Use only the caller-provided, once-unsealed labels and already frozen predictions."""
    y = np.asarray(y)
    require(y.shape == (N_VAL,) and np.issubdtype(y.dtype, np.integer)
            and ((y >= 0) & (y <= 4)).all(), "Invalid validation grades")
    support = np.bincount(y, minlength=5)
    require((support > 0).all(), "Validation grade missing")
    require(set(predictions) == {(b, s) for b in BUDGETS for s in SEEDS}, "Invalid group coverage")

    # Use the frozen feature-cache IDs without accessing the validation label manifest.
    with np.load(BASE / "stage6/run01/A1/features.npz", allow_pickle=False) as features:
        ids = features["image_ids"][-N_VAL:]
    require(ids.shape == (N_VAL,) and len(set(ids)) == N_VAL, "Invalid validation ID order")
    with STAGE61_REPORT.open(encoding="utf-8-sig", newline="") as handle:
        archive = {(int(row["budget"]), int(row["seed"]), row["method"]): row for row in csv.DictReader(handle)}
    full_matrix, full = historical_full(support)
    detail, summaries, confusion, pairs, changes, gates, mechanisms, decisions = ([] for _ in range(8))
    confusion.extend(confusion_rows({"budget": "", "seed": "", "method": "Full LP"}, full_matrix))
    for budget in BUDGETS:
        collected = {method: [] for method in (*METHODS, *HISTORICAL)}
        references = {method: [] for method in collected if method != "D6"}
        for seed in SEEDS:
            group = predictions[budget, seed]
            require(set(group) == set(METHODS), f"Invalid method coverage for {budget}/{seed}")
            archived = historical_predictions(budget, seed, y, ids)
            labels = dict(archived)
            for method, prob in group.items():
                prob = np.asarray(prob)
                require(prob.shape == (N_VAL, 5) and np.isfinite(prob).all() and (prob >= 0).all()
                        and np.allclose(prob.sum(axis=1), 1, rtol=0, atol=1e-6),
                        f"Invalid probabilities for {budget}/{seed}/{method}")
                labels[method] = prob.argmax(axis=1)
            require(np.array_equal(labels["C0"], archived["C0"]), "C0 validation prediction mismatch")
            seed_metrics = {}
            for method in collected:
                matrix = from_predictions(y, labels[method])
                require(np.array_equal(matrix.sum(axis=1), support), "Validation confusion matrix support differs")
                stats = measure(matrix)
                if method in (*HISTORICAL, "C0"):
                    compare_archive(stats, archive[budget, seed, method])
                tags = {"budget": budget, "seed": seed, "method": method}
                row = {**tags, **stats,
                       "zero_probability_fraction": float(np.mean(group[method] == 0)) if method in group else "",
                       "zero_recall": ",".join(str(i) for i in range(5) if stats[f"recall{i}"] == 0)}
                detail.append(row)
                collected[method].append(row)
                seed_metrics[method] = stats
                confusion.extend(confusion_rows(tags, matrix))
            candidate = labels["D6"]
            a = seed_metrics["D6"]
            for method in references:
                tags = {"budget": budget, "seed": seed, "method": "D6", "reference": method}
                delta, changed = paired(y, candidate, labels[method], a, seed_metrics[method])
                row = {**tags, **delta}
                pairs.append(row)
                references[method].append(row)
                changes.extend({**tags, "validation_row_0based": int(i), "truth": int(y[i]),
                                "candidate_grade": int(candidate[i]), "reference_grade": int(labels[method][i])}
                               for i in changed)
            pairs.append({
                "budget": budget, "seed": seed, "method": "D6", "reference": "Full LP",
                **{key: (a[key] - full[key]) * 100 for key in METRICS},
                "delta_hits": a["hits"] - FULL_HITS,
                "delta_DR3_hits": a["DR3_hits"] - full["DR3_hits"],
                "sample_pairing": full["sample_pairing"],
            })
        for method, records in collected.items():
            hits = sum(row["hits"] for row in records)
            missing = [f"{row['seed']}/DR{i}" for row in records
                       for i in range(5) if row[f"recall{i}"] == 0]
            summaries.append({
                "budget": budget, "method": method,
                **{key: float(np.mean([row[key] for row in records])) for key in METRICS},
                "hits": hits, "prediction_count": len(SEEDS) * N_VAL,
                **{key: sum(row[key] for row in records) for key in
                   ("DR3_hits", "DR3_support", "DR2_to_DR3", "DR3_to_DR2", "errors_two_or_more_grades")},
                "grade_mae": float(np.mean([row["grade_mae"] for row in records])),
                "zero_recall": ",".join(missing),
                "full_LP_gap_hits": len(SEEDS) * FULL_HITS - hits,
                "full_LP_gap_pp": 100 * (len(SEEDS) * FULL_HITS - hits) / (len(SEEDS) * N_VAL),
                "matches_full_LP_accuracy": hits >= len(SEEDS) * FULL_HITS,
            })
        candidate_summary = next(row for row in summaries if row["budget"] == budget and row["method"] == "D6")
        budget_gates = {method: gate(budget, method, rows, candidate_summary["hits"],
                                     candidate_summary["zero_recall"].split(",") if candidate_summary["zero_recall"] else [])
                        for method, rows in references.items()}
        gates.extend(budget_gates.values())
        for mechanism, controls in MECHANISMS.items():
            failed = [control for control in controls if not budget_gates[control]["stable_win"]]
            mechanisms.append({"budget": budget, "mechanism": mechanism, "controls": ",".join(controls),
                               "failed_controls": ",".join(failed), "supports_claim": not failed})
        failed = [method for method in REQUIRED if not budget_gates[method]["stable_win"]]
        decisions.append({
            "budget": budget, "analysis_role": "primary" if budget == 10 else "feasibility",
            "candidate_gate": not failed, "failed_required_controls": ",".join(failed),
            "C4_stable_win": budget_gates["C4"]["stable_win"],
            "retained_method": ("A0" if budget == 10 else "A1") if failed else "D6 proposed",
            **{key: candidate_summary[key] for key in
               ("hits", "prediction_count", "full_LP_gap_hits", "full_LP_gap_pp", "matches_full_LP_accuracy")},
        })
    out = Path(out)
    for filename, rows in [
        ("seeds", detail), ("summary", summaries), ("confusion", confusion), ("paired_pp", pairs),
        ("gates", gates), ("mechanisms", mechanisms), ("decisions", decisions), ("historical_full", [full]),
    ]:
        write_csv(out / f"{filename}.csv", rows)
    artifacts = BASE / "stage6_3" / out.name
    write_csv(artifacts / "disagreements.csv", changes,
              ("budget", "seed", "method", "reference", "validation_row_0based", "truth",
               "candidate_grade", "reference_grade"))
    return decisions
