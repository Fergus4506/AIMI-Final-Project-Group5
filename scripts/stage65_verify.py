"""Independently verify Stage 6.5 reports using the once-loaded validation grades."""
import csv
import math
from pathlib import Path

import numpy as np


SUPPORT = (216, 40, 111, 21, 33)
BUDGETS = (10, 40)
SEEDS = (17, 42, 2026)
HEADS = ("C-Match", "C-CAB", "C-Class", "C-Mean", "D-Count")
ARMS = ("F", "E", "W", "EW")
HISTORY = ("A0", "A1", "C3")
RATES = ("accuracy", "macro_f1", *(f"recall{i}" for i in range(5)),
         *(f"precision{i}" for i in range(5)))
INTERACTION_RATES = (*RATES, "ce_delta")
INTERACTION_COUNTS = ("delta_hits", "delta_DR3_hits", "DR2_to_DR3_delta", "DR3_to_DR2_delta")


def read_rows(out, filename, fields):
    with (out / (filename + ".csv")).open(encoding="utf-8-sig", newline="") as stream:
        rows = {}
        for row in csv.DictReader(stream):
            key = tuple(row[field] for field in fields)
            require(key not in rows, f"Duplicate {filename} row {key}")
            rows[key] = row
    return rows


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check_fields(row, expected, context):
    for field, value in expected.items():
        raw = row[field]
        if isinstance(value, bool):
            same = raw == str(value)
        elif isinstance(value, str):
            same = raw == value
        elif isinstance(value, (int, np.integer)):
            same = int(raw) == value
        else:
            same = math.isclose(float(raw), value, rel_tol=0, abs_tol=1e-6)
        require(same, f"{context}: {field} expected {value}, got {raw}")


def scores(matrix):
    actual = matrix.sum(axis=1)
    predicted = matrix.sum(axis=0)
    diagonal = matrix.diagonal()
    return {
        "hits": int(diagonal.sum()), "accuracy": float(diagonal.sum() / sum(SUPPORT)),
        "macro_f1": float(np.mean(2 * diagonal / (actual + predicted))),
        "DR3_hits": diagonal[3], "DR3_support": actual[3],
        "DR2_to_DR3": matrix[2, 3], "DR3_to_DR2": matrix[3, 2],
        "grade_mae": float(sum(matrix[i, j] * abs(i - j) for i in range(5)
                               for j in range(5)) / sum(SUPPORT)),
        "errors_two_or_more_grades": sum(matrix[i, j] for i in range(5) for j in range(5)
                                         if abs(i - j) >= 2),
        **{f"recall{i}": diagonal[i] / actual[i] for i in range(5)},
        **{f"precision{i}": diagonal[i] / max(1, predicted[i]) for i in range(5)},
        **{f"predicted{i}": predicted[i] for i in range(5)},
    }


def verify_results(out, y, values, history=None):
    """Verify scores and contrasts without opening any label or prediction archives."""
    out = Path(out)
    y = np.asarray(y)
    require(y.shape == (421,) and y.dtype.kind in "iu" and np.all((y >= 0) & (y < 5)),
            "Invalid validation labels")
    np.testing.assert_array_equal(np.bincount(y.astype(int), minlength=5), SUPPORT)
    methods = {f"{head}_{arm}" for head in HEADS for arm in ARMS}
    groups = {(b, s) for b in BUDGETS for s in SEEDS}
    require(set(values) == groups, "Incomplete validation groups")
    seed_rows = read_rows(out, "seeds", ("budget", "seed", "method"))
    matrices = read_rows(out, "confusion", ("budget", "seed", "method", "truth"))
    summaries = read_rows(out, "summary", ("budget", "method"))
    pairs = read_rows(out, "paired_pp", ("budget", "seed", "method", "reference"))
    gates = read_rows(out, "gates", ("budget", "method", "reference"))
    interactions = read_rows(out, "interaction", ("budget", "seed", "method"))
    decisions = read_rows(out, "decisions", ("budget",))
    full_rows = read_rows(out, "historical_full", ("source",))
    labels, stats = {}, {}
    for b, s in sorted(groups):
        require(set(values[b, s]) == methods, f"Incomplete method matrix for {b}/{s}")
        for method in sorted(methods | set(HISTORY)):
            k = str(b), str(s), method
            matrix = np.array([[int(matrices[(*k, str(i))][f"pred{j}"]) for j in range(5)]
                               for i in range(5)])
            np.testing.assert_array_equal(matrix.sum(axis=1), SUPPORT)
            require(np.all(matrix >= 0), f"Negative confusion count for {k}")
            if method in methods:
                prob = np.asarray(values[b, s][method], dtype=np.float64)
                require(prob.shape == (421, 5) and np.isfinite(prob).all()
                        and np.all((prob >= 0) & (prob <= 1))
                        and np.all(np.abs(prob.sum(axis=1) - 1) <= 1e-6),
                        f"Invalid probabilities for {k}")
                labels[k] = prob.argmax(axis=1)
            elif history is not None:
                labels[k] = history[b, s][method]
            if k in labels:
                actual = np.zeros((5, 5), dtype=int)
                np.add.at(actual, (y, labels[k]), 1)
                np.testing.assert_array_equal(matrix, actual, err_msg=str(k))
            score = scores(matrix)
            if method in methods:
                score["ce"] = -float(np.log(np.maximum(prob[np.arange(421), y], 1e-12)).mean())
            else:
                score["ce"] = ""
            check_fields(seed_rows[k], score, k)
            stats[k] = score
    require(set(seed_rows) == set(stats), "Unexpected seed metrics rows")
    full_key = "", "", "Full LP"
    full = np.array([[int(matrices[(*full_key, str(i))][f"pred{j}"]) for j in range(5)]
                     for i in range(5)])
    np.testing.assert_array_equal(full.sum(axis=1), SUPPORT)
    require(full.trace() == 351 and np.all(full >= 0), "Invalid Full LP confusion matrix")
    full_score = scores(full)
    check_fields(full_rows["Stage 4 selected full-label LP",], full_score, full_key)
    require(len(full_rows) == 1 and
            set(matrices) == {(*k, str(i)) for k in (*stats, full_key) for i in range(5)},
            "Unexpected confusion or Full LP rows")

    contrasts = {(f"{head}_{candidate}", f"{head}_{reference}")
                 for head in HEADS for candidate, reference in
                 (("E", "F"), ("W", "F"), ("EW", "E"), ("EW", "W"), ("EW", "F"))}
    contrasts.update(("C-Match_E", method) for method in HISTORY)
    deltas = {}
    checked_gates = {}
    checked_interactions = set()
    for budget in map(str, BUDGETS):
        for method in methods | set(HISTORY):
            records = [stats[budget, str(seed), method] for seed in SEEDS]
            hits = sum(row["hits"] for row in records)
            check_fields(summaries[budget, method], {
                **{field: np.mean([row[field] for row in records])
                   for field in (*RATES, "grade_mae", *(("ce",) if method in methods else ()))},
                "hits": hits, "full_LP_gap_hits": 1053 - hits,
                "full_LP_gap_pp": 100 * (1053 - hits) / 1263,
                "matches_full_LP_accuracy": hits >= 1053,
                "full_LP_macro_f1_gap_pp": 100 * (full_score["macro_f1"] -
                                                  np.mean([row["macro_f1"] for row in records])),
                "full_LP_DR3_recall_gap_pp": 100 * (full_score["recall3"] -
                                                   np.mean([row["recall3"] for row in records])),
            }, (budget, method))
        for method, reference in sorted(contrasts):
            hits, positive_recall, pair_values = 0, True, []
            for seed in map(str, SEEDS):
                k = budget, seed, method
                ref = budget, seed, reference
                pair_key = (*k, reference)
                a, b = stats[k], stats[ref]
                hits += a["hits"]
                positive_recall &= all(a[f"recall{i}"] > 0 for i in range(5))
                changed = {field: 100 * (a[field] - b[field]) for field in RATES}
                changed.update(delta_hits=a["hits"] - b["hits"],
                               delta_DR3_hits=a["DR3_hits"] - b["DR3_hits"],
                               DR2_to_DR3_delta=a["DR2_to_DR3"] - b["DR2_to_DR3"],
                               DR3_to_DR2_delta=a["DR3_to_DR2"] - b["DR3_to_DR2"])
                if reference in methods:
                    changed["ce_delta"] = a["ce"] - b["ce"]
                else:
                    changed["ce_delta"] = ""
                row = pairs[pair_key]
                if ref in labels:
                    left, right = labels[k], labels[ref]
                    saved = (left == y) & (right != y)
                    harmed = (right == y) & (left != y)
                    changed.update(saved=saved.sum(), harmed=harmed.sum(),
                                   disagreements=(left != right).sum(),
                                   wrong_to_wrong=((left != right) & ~saved & ~harmed).sum(),
                                   DR2_rescued=(saved & (y == 2)).sum(),
                                   DR2_new_errors=(harmed & (y == 2)).sum())
                require(int(row["saved"]) - int(row["harmed"]) == changed["delta_hits"],
                        f"Paired net hits mismatch for {pair_key}")
                require(int(row["disagreements"]) == sum(int(row[field]) for field in
                        ("saved", "harmed", "wrong_to_wrong")), f"Disagreement mismatch for {pair_key}")
                check_fields(row, changed, pair_key)
                pair_values.append(changed)
                deltas[pair_key] = changed
            total = sum(row["delta_hits"] for row in pair_values)
            f1_pp = float(np.mean([row["macro_f1"] for row in pair_values]))
            wins = sum(row["delta_hits"] > 0 for row in pair_values)
            margin = total >= 13
            exception = reference == "A0" and not margin and hits >= 1053 and total > 0
            gate_key = budget, method, reference
            stable_win = (margin or exception) and wins >= 2 and f1_pp >= -1 and positive_recall
            check_fields(gates[gate_key], {
                "delta_hits": total, "accuracy_pp": total * 100 / 1263, "macro_f1_pp": f1_pp,
                "wins": wins, "accuracy_margin_ok": margin, "A0_exception_used": exception,
                "wins_ok": wins >= 2, "macro_f1_ok": f1_pp >= -1,
                "all_recall_positive": positive_recall,
                "stable_win": stable_win,
            }, gate_key)
            checked_gates[gate_key] = stable_win
        for head in HEADS:
            differences = []
            for seed in map(str, SEEDS):
                early = deltas[budget, seed, f"{head}_EW", f"{head}_E"]
                fixed = deltas[budget, seed, f"{head}_W", f"{head}_F"]
                difference = {field: early[field] - fixed[field]
                              for field in (*INTERACTION_RATES, *INTERACTION_COUNTS)}
                key = budget, seed, head
                check_fields(interactions[key], difference, key)
                checked_interactions.add(key)
                differences.append(difference)
            key = budget, "", head
            check_fields(interactions[key], {
                **{field: np.mean([row[field] for row in differences]) for field in INTERACTION_RATES},
                **{field: sum(row[field] for row in differences) for field in INTERACTION_COUNTS},
            }, key)
            checked_interactions.add(key)
        check_fields(decisions[budget,], {
            **{f"C_Match_E_vs_{ref.removeprefix('C-Match_')}":
               checked_gates[budget, "C-Match_E", ref] for ref in ("C-Match_F", *HISTORY)},
            "W_vs_F_stable_heads": ",".join(head for head in HEADS
                                           if checked_gates[budget, f"{head}_W", f"{head}_F"]),
            "EW_vs_E_stable_heads": ",".join(head for head in HEADS
                                            if checked_gates[budget, f"{head}_EW", f"{head}_E"]),
            "fallback_method": "A0" if budget == "10" else "A1",
            "analysis_role": "primary" if budget == "10" else "feasibility",
            "C_Match_E_matches_full_LP_accuracy":
                sum(stats[budget, str(seed), "C-Match_E"]["hits"] for seed in SEEDS) >= 1053,
        }, budget)
    require(set(deltas) == set(pairs) and set(checked_gates) == set(gates), "Unexpected contrasts")
    require(checked_interactions == set(interactions), "Unexpected interaction rows")
    require(set(decisions) == {(str(b),) for b in BUDGETS}, "Unexpected decision rows")
    require(set(summaries) == {(b, name) for b, _, name in stats}, "Unexpected summary rows")
    return {"probabilities": len(groups) * len(methods), "matrices": len(stats) + 1,
            "pairs": len(deltas), "gates": len(checked_gates),
            "interactions": len(checked_interactions), "decisions": len(decisions),
            "historical_pairs_recomputed": history is not None}
