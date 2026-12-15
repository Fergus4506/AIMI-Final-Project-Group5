"""Evaluate the frozen Stage 6.6 recipes on the single unsealed validation split."""
import numpy as np

from stage66_metrics import (
    BUDGETS, CONTRASTS, HEADS, METHODS, SEEDS, confusion_rows, dr2_counts,
    measure, require, summarize_pair, write_csv,
)

SUPPORT = (216, 40, 111, 21, 33)


def gate(tags, pairs, scores):
    delta_hits = sum(row["delta_hits"] for row in pairs)
    delta_macro_f1 = float(np.mean([row["delta_macro_f1"] for row in pairs]))
    winning_seeds = [seed for seed, row in zip(SEEDS, pairs) if row["delta_hits"] > 0]
    zero_recall = [f"{seed}/DR{grade}" for seed, row in zip(SEEDS, scores)
                   for grade in range(5) if row[f"hits{grade}"] == 0]
    checks = {
        "accuracy_margin_ok": delta_hits >= 13,
        "wins_ok": len(winning_seeds) >= 2,
        "macro_f1_ok": delta_macro_f1 >= -0.01,
        "all_recall_positive": not zero_recall,
    }
    return {
        **tags, "delta_hits": delta_hits,
        "delta_hits3": sum(row["delta_hits3"] for row in pairs),
        "delta_accuracy": delta_hits / (len(SEEDS) * sum(SUPPORT)),
        "delta_macro_f1": delta_macro_f1,
        "disagreements": sum(row["disagreements"] for row in pairs),
        "winning_seeds": ",".join(map(str, winning_seeds)), "wins": len(winning_seeds),
        "zero_recall": ",".join(zero_recall),
        **checks, "stable_win": all(checks.values()),
    }


def decide(budget, head, gates, scores):
    primary = budget == 10 and head == "C-Match"
    wins = {name for name, row in gates.items() if row["stable_win"]}
    dr3_noninferior = gates["T0"]["delta_hits3"] >= 0
    primary_effective = {"T0", "T1", "T2"} <= wins and dr3_noninferior
    class_contribution = primary_effective and {"T3", "T6", "T7"} <= wins
    calibrated_hits = gates["T2c"]["delta_hits"]
    scale_sensitive = gates["T2"]["delta_hits"] > 0 and calibrated_hits <= 0
    hits = sum(row["hits"] for row in scores)
    hits3 = sum(row["hits3"] for row in scores)
    accuracy = hits / (len(SEEDS) * sum(SUPPORT))
    macro_f1 = float(np.mean([row["macro_f1"] for row in scores]))
    accuracy_target_hits, macro_f1_target, dr3_target_hits = (
        (1026, 0.60, 19) if budget == 10 else (1053, 0.67, 29)
    )
    return {
        "budget": budget, "head": head, "primary": primary,
        "primary_effective": primary_effective if primary else None,
        "ensemble_only": bool(wins & {"T0", "T1"}) and "T2" not in wins if primary else None,
        "dr3_noninferior_to_t0": dr3_noninferior,
        "class_contribution": class_contribution if primary else None,
        "shrinkage_benefit": primary_effective and "T4" in wins if primary else None,
        "t5_minus_t2_hits": gates["T2"]["delta_hits"],
        "t5c_minus_t2c_hits": calibrated_hits, "scale_sensitive": scale_sensitive,
        "hits": hits, "prediction_count": len(SEEDS) * sum(SUPPORT), "accuracy": accuracy,
        "macro_f1": macro_f1, "hits3": hits3, "support3": len(SEEDS) * SUPPORT[3],
        "recall3": hits3 / (len(SEEDS) * SUPPORT[3]),
        "accuracy_target_hits": accuracy_target_hits, "macro_f1_target": macro_f1_target,
        "dr3_target_hits": dr3_target_hits,
        "accuracy_target_met": hits >= accuracy_target_hits,
        "macro_f1_target_met": macro_f1 >= macro_f1_target,
        "dr3_target_met": hits3 >= dr3_target_hits,
        "retained_fallback": ("A0" if budget == 10 else "A1")
        if (primary and not primary_effective) or budget == 40 else "",
    }


def evaluate(y, values, out):
    """Write validation aggregates and return the four head/budget decisions."""
    require(y.shape == (sum(SUPPORT),) and np.issubdtype(y.dtype, np.integer)
            and (y >= 0).all() and (y < 5).all()
            and tuple(np.bincount(y.astype(np.intp), minlength=5)) == SUPPORT,
            "Invalid validation grade counts")
    require(set(values) == {(b, s, h) for b in BUDGETS for s in SEEDS for h in HEADS},
            "Invalid validation group coverage")

    tables = {name: [] for name in ("metrics", "confusion", "dr2_confusion", "paired",
                                   "gates", "decisions")}
    scores, paired = {}, {}
    for (budget, seed, head), recipes in sorted(values.items()):
        tags = {"budget": budget, "seed": seed, "head": head}
        require(set(recipes) == set(METHODS), f"Invalid recipe coverage in {tags}")
        preds, dr2 = {}, {}
        for method in METHODS:
            prob = recipes[method]
            require(prob.shape == (len(y), 5) and np.issubdtype(prob.dtype, np.floating)
                    and np.isfinite(prob).all() and (prob >= 0).all()
                    and np.allclose(prob.sum(axis=1), 1, atol=1e-6, rtol=0),
                    f"Invalid validation probabilities in {tags}/{method}")
            coords = {**tags, "method": method}
            preds[method] = prob.argmax(axis=1)
            score, matrix = measure(y, prob.astype(np.float64, copy=False), preds[method])
            scores[budget, seed, head, method] = score
            dr2[method] = dr2_counts(matrix)
            tables["metrics"].append({**coords, **score})
            tables["confusion"].extend(confusion_rows(coords, matrix))
            tables["dr2_confusion"].append({**coords, **dr2[method]})
        for candidate, reference in CONTRASTS:
            pair = summarize_pair(
                y, preds[candidate], preds[reference], scores[budget, seed, head, candidate],
                scores[budget, seed, head, reference],
            )
            require(pair["delta_hits"] == pair["saved"] - pair["harmed"],
                    f"Invalid paired accounting in {tags}/{candidate}/{reference}")
            row = {
                **tags, "candidate": candidate, "reference": reference, **pair,
                **{f"delta_{key}": count - dr2[reference][key]
                   for key, count in dr2[candidate].items()},
            }
            paired[budget, seed, head, candidate, reference] = row
            tables["paired"].append(row)

    for budget in BUDGETS:
        for head in HEADS:
            gates = {}
            for candidate, reference in CONTRASTS:
                tags = {"budget": budget, "head": head,
                        "candidate": candidate, "reference": reference}
                gates[reference] = gate(
                    tags, [paired[budget, seed, head, candidate, reference] for seed in SEEDS],
                    [scores[budget, seed, head, candidate] for seed in SEEDS],
                )
            tables["gates"].extend(gates.values())
            tables["decisions"].append(decide(
                budget, head, gates, [scores[budget, seed, head, "T5"] for seed in SEEDS],
            ))

    out.mkdir(parents=True, exist_ok=True)
    for name, rows in tables.items():
        write_csv(out / f"val_{name}.csv", rows)
    return tables["decisions"]
