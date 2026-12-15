"""Report Stage 6.6 training OOF diagnostics and evaluate the G2 trigger."""
import json
from itertools import combinations

import numpy as np

from stage63_eval import BUDGETS, SEEDS, confusion_rows, require, write_csv

HEADS = ("C-Match", "D-Count")
SIZES = {10: 238, 40: 953}
EPOCHS = (10, 20, 30, 50, 100)
METHODS = (*(f"T{i}" for i in range(8)), "T2c", "T5c")
CONTRASTS = (*(("T5", method) for method in METHODS[:8] if method != "T5"),
             ("T5c", "T2c"))


def validate(groups):
    require(set(groups) == {(b, s, h) for b in BUDGETS for s in SEEDS for h in HEADS},
            "Incorrect OOF group coverage")
    for key, (y, raw, methods) in groups.items():
        n = SIZES[key[0]]
        require(y.shape == (n,) and np.issubdtype(y.dtype, np.integer)
                and set(y) == set(range(5)), f"Invalid OOF truth in {key}")
        require(raw.shape == (n, len(EPOCHS), 5), f"Invalid raw shape in {key}")
        require(set(methods) == set(METHODS), f"Invalid recipe coverage in {key}")
        for name, prob in (("raw", raw), *methods.items()):
            require((name == "raw" or prob.shape == (n, 5))
                    and np.issubdtype(prob.dtype, np.floating)
                    and np.isfinite(prob).all() and (prob >= 0).all()
                    and np.allclose(prob.sum(axis=-1), 1, atol=1e-6, rtol=0),
                    f"Invalid OOF probabilities in {key}/{name}")


def measure(y, prob, pred):
    matrix = np.bincount(5 * y.astype(np.intp) + pred, minlength=25).reshape(5, 5)
    hits = matrix.diagonal()
    support = matrix.sum(axis=1)
    predicted = matrix.sum(axis=0)
    precision = np.divide(hits, predicted, out=np.zeros(5), where=predicted > 0)
    metrics = {
        "hits": int(hits.sum()),
        "accuracy": float(hits.sum() / len(y)),
        "macro_f1": float(np.mean(2 * hits / (support + predicted))),
        "ce": float(-np.log(np.maximum(prob[np.arange(len(y)), y], 1e-12)).mean()),
    }
    for grade in range(5):
        metrics.update({
            f"hits{grade}": int(hits[grade]),
            f"support{grade}": int(support[grade]),
            f"predicted{grade}": int(predicted[grade]),
            f"precision{grade}": float(precision[grade]),
            f"recall{grade}": float(hits[grade] / support[grade]),
        })
    return metrics, matrix


def summarize_pair(y, a, b, scores_a, scores_b):
    """Describe candidate a relative to reference b on aligned rows."""
    a_correct = a == y
    b_correct = b == y
    saved = a_correct & ~b_correct
    harmed = ~a_correct & b_correct
    row = {
        "disagreements": int((a != b).sum()),
        "both_correct": int((a_correct & b_correct).sum()),
        "both_wrong": int((~a_correct & ~b_correct).sum()),
        "saved": int(saved.sum()),
        "harmed": int(harmed.sum()),
        **{f"delta_{key}": scores_a[key] - scores_b[key]
           for key in ("accuracy", "macro_f1", "ce", "hits", "hits3")},
    }
    for grade in range(5):
        row[f"saved{grade}"] = int((saved & (y == grade)).sum())
        row[f"harmed{grade}"] = int((harmed & (y == grade)).sum())
    return row


def dr2_counts(matrix):
    return {f"DR{a}_to_DR{b}": int(matrix[a, b])
            for grade in (0, 1, 3, 4) for a, b in ((2, grade), (grade, 2))}


def trigger(rows):
    per_seed = []
    for seed in SEEDS:
        baseline = rows[seed, "T0"]
        uniform = rows[seed, "T2"]
        qualifies = baseline["delta_hits"] >= -2 and any(
            baseline[key] > 0 for key in ("delta_hits", "delta_macro_f1", "delta_hits3")
        )
        per_seed.append({
            "seed": seed,
            "t5_minus_t0_hits": baseline["delta_hits"],
            "t5_minus_t0_macro_f1": baseline["delta_macro_f1"],
            "t5_minus_t0_dr3_hits": baseline["delta_hits3"],
            "qualifies": qualifies,
            "t5_minus_t2_hits": uniform["delta_hits"],
            "t5_vs_t2_disagreements": uniform["disagreements"],
        })
    qualifying = sum(row["qualifies"] for row in per_seed)
    total_hits = sum(row["t5_minus_t2_hits"] for row in per_seed)
    disagreements = sum(row["t5_vs_t2_disagreements"] for row in per_seed)
    reasons = [
        reason for failed, reason in (
            (qualifying < 2, "Fewer than two seeds qualified against T0."),
            (disagreements == 0, "T5 and T2 predictions never differed."),
            (total_hits < 0, "T5 had fewer total correct predictions than T2."),
        ) if failed
    ]
    return {
        "proceed": not reasons, "budget": 10, "head": "C-Match",
        "per_seed": per_seed, "qualifying_seeds": qualifying,
        "total_t5_minus_t2_hits": total_hits, "total_t5_vs_t2_disagreements": disagreements,
        "stop_reasons": reasons,
    }


def report(groups, out):
    """Write aggregate diagnostics and return whether G2 authorizes moving forward."""
    validate(groups)
    rows = {name: [] for name in ("metrics", "confusion", "complementarity", "oracle",
                                 "comparisons", "dr2_confusion")}
    trigger_rows = {}
    epoch_names = tuple(f"epoch{epoch}" for epoch in EPOCHS)
    for (budget, seed, head), (y, raw, methods) in sorted(groups.items()):
        tags = {"budget": budget, "seed": seed, "head": head}
        probabilities = {**dict(zip(epoch_names, raw.transpose(1, 0, 2))),
                         **{name: methods[name] for name in METHODS}}
        preds = {name: prob.argmax(axis=1) for name, prob in probabilities.items()}
        scores, dr2 = {}, {}
        for name, prob in probabilities.items():
            coords = {**tags, "method": name}
            scores[name], matrix = measure(y, prob, preds[name])
            dr2[name] = dr2_counts(matrix)
            rows["metrics"].append({**coords, **scores[name]})
            rows["confusion"].extend(confusion_rows(coords, matrix))
            rows["dr2_confusion"].append({**coords, **dr2[name]})

        oracle_hit = (raw.argmax(axis=-1) == y[:, None]).any(axis=1)
        for grade in ("all", *range(5)):
            selected = np.ones(len(y), dtype=bool) if grade == "all" else y == grade
            n = int(selected.sum())
            hits = int(oracle_hit[selected].sum())
            rows["oracle"].append({
                **tags, "grade": grade, "support": n, "at_least_one_correct": hits,
                "all_wrong": n - hits, "at_least_one_correct_rate": hits / n,
                "all_wrong_rate": (n - hits) / n,
            })

        for table, pairs in (("complementarity", combinations(epoch_names, 2)),
                             ("comparisons", CONTRASTS)):
            for candidate, reference in pairs:
                pair = summarize_pair(y, preds[candidate], preds[reference],
                                      scores[candidate], scores[reference])
                rows[table].append({
                    **tags, "candidate": candidate, "reference": reference, **pair,
                    **{f"delta_{key}": value - dr2[reference][key]
                       for key, value in dr2[candidate].items()},
                })
                if budget == 10 and head == "C-Match" and candidate == "T5":
                    trigger_rows[seed, reference] = pair

    decision = trigger(trigger_rows)
    out.mkdir(parents=True, exist_ok=True)
    for name, records in rows.items():
        write_csv(out / f"{name}.csv", records)
    with (out / "trigger.json").open("x", encoding="utf-8") as handle:
        json.dump(decision, handle, indent=2)
        handle.write("\n")
    return decision["proceed"]
