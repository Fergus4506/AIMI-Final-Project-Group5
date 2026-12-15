"""Stage 7 development-validation metrics and decisions from in-memory inputs."""

import csv
from pathlib import Path

import numpy as np

BUDGETS = {5: 119, 10: 238, 20: 476, 40: 953, 100: 2383}
SEEDS = (17, 42, 2026)
METHODS = ("A0", "A1", "C-Match", "D-Mean", "T0", "T2", "T2c", "T5")
COUNTS = np.array([216, 40, 111, 21, 33])
DISTANCE = np.abs(np.arange(5)[:, None] - np.arange(5))
PAIRS = (
    ("A1", "A0"), ("T0", "A1"), ("T0", "C-Match"), ("T0", "D-Mean"),
    ("T2", "T0"), ("T2c", "T2"), ("T5", "T2"), ("T5", "T2c"),
    ("T5", "A0"), ("T5", "FullA0"),
)
RAW_PAIRS = (("T5", "RawT5"), ("T5", "A1"), ("RawT5", "A0"),
             ("RawT5", "FullA0"))
BOOT_METRICS = ("accuracy", "macro_f1", "recall_3")


def metric_values(cm):
    """Accept a single matrix or a stack of 5 by 5 matrices."""
    hit = np.diagonal(cm, axis1=-2, axis2=-1)
    actual = cm.sum(axis=-1)
    predicted = cm.sum(axis=-2)
    total = actual.sum(axis=-1)
    precision = hit / np.maximum(predicted, 1)
    recall = hit / np.maximum(actual, 1)
    f1 = 2 * hit / np.maximum(actual + predicted, 1)
    expected = (actual[..., :, None] * predicted[..., None, :] * DISTANCE**2).sum(
        axis=(-2, -1)
    )
    observed = (cm * DISTANCE**2).sum(axis=(-2, -1))
    qwk = 1 - total * observed / np.where(expected > 0, expected, np.nan)
    result = dict(accuracy=hit.sum(axis=-1) / total, macro_f1=f1.mean(axis=-1),
                  qwk=qwk, correct=hit.sum(axis=-1),
                  severe_errors=(cm * (DISTANCE >= 2)).sum(axis=(-2, -1)))
    for grade in range(5):
        for name, values in (("precision", precision), ("recall", recall),
                             ("hits", hit), ("true", actual), ("predicted", predicted)):
            result[f"{name}_{grade}"] = values[..., grade]
    for grade in (1, 3, 4):
        result[f"errors_{grade}_to_2"] = cm[..., grade, 2]
        result[f"errors_2_to_{grade}"] = cm[..., 2, grade]
    return result


def _write(out, name, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with (out / f"val_{name}.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fields)
        writer.writeheader()
        writer.writerows(rows)


def _summaries(identity, rows, metrics):
    for name in metrics:
        available = [(row["seed"], row[name]) for row in rows
                     if row[name] is not None]
        seeds = [seed for seed, _ in available]
        values = np.array([value for _, value in available])
        yield {**identity, "metric": name, "n": len(values),
               "mean": values.mean() if len(values) else None,
               "sample_sd": values.std(ddof=1) if len(values) > 1 else None,
               "min": values.min() if len(values) else None,
               "max": values.max() if len(values) else None,
               "min_seeds": "|".join(str(s) for s, v in zip(seeds, values)
                                     if v == values.min()),
               "max_seeds": "|".join(str(s) for s, v in zip(seeds, values)
                                     if v == values.max())}


def _quality(left, right):
    return (all(row[f"hits_{grade}"] > 0 for row in left for grade in range(5))
            and np.mean([a["macro_f1"] - b["macro_f1"]
                         for a, b in zip(left, right)]) >= -.01 - 1e-12)


def _decision(method, budget, left, right):
    correct = sum(row["correct"] for row in left)
    delta = [a["correct"] - b["correct"] for a, b in zip(left, right)]
    macro_delta = float(np.mean([a["macro_f1"] - b["macro_f1"]
                                 for a, b in zip(left, right)]))
    catch = correct >= 351 * len(left)
    quality = bool(_quality(left, right)) if budget < 100 else None
    wins = sum(d > 0 for d in delta)
    # Accuracy is rational. Compare integer totals for percentage-point gates.
    advance = (quality and wins >= 2 and
               (100 * sum(delta) >= 421 * len(delta) or (catch and sum(delta) > 0))
               if budget < 100 else None)
    local = (not advance and macro_delta >= .02 - 1e-12 and
             100 * sum(delta) >= -421 * len(delta) if budget < 100 else None)
    return dict(method=method, budget=budget, accuracy=correct / (421 * len(left)),
                accuracy_delta=sum(delta) / (421 * len(delta)),
                macro_f1_delta=macro_delta, catch_up=catch,
                seed_catch_up={str(row["seed"]): row["correct"] >= 351 for row in left},
                quality=quality, wins=wins, advance=advance, local_value=local)


def evaluate(y, values, out):
    """Score a complete sealed 122-result matrix and write aggregate CSVs."""
    y = np.asarray(y)
    if y.shape != (421,) or not np.isin(y, range(5)).all():
        raise ValueError("Expected 421 integer labels from 0 through 4")
    y = y.astype(int)
    if not np.array_equal(np.bincount(y, minlength=5), COUNTS):
        raise ValueError("Unexpected validation class counts")
    expected = {(b, s, m) for b in BUDGETS for m in METHODS
                for s in (SEEDS[:1] if b == 100 and m in ("A0", "A1") else SEEDS)}
    expected |= {(b, s, "RawT5") for b in (10, 40) for s in SEEDS}
    if values.keys() != expected:
        raise ValueError("Incomplete or unexpected Stage 7 prediction matrix")

    rng = np.random.default_rng(7007)
    draws = np.concatenate([
        rng.choice(np.flatnonzero(y == c), size=(2000, n))
        for c, n in enumerate(COUNTS)
    ], axis=1)
    offsets = 25 * np.arange(len(draws))[:, None]
    scores, samples, predictions = {}, {}, {}
    confusion = []
    for key in sorted(expected):
        probs = np.asarray(values[key])
        if (probs.shape != (421, 5) or not np.isfinite(probs).all()
                or np.any(probs < 0)
                or not np.allclose(probs.sum(axis=1), 1, atol=1e-6, rtol=0)):
            raise ValueError(f"Invalid probabilities for {key}")
        budget, seed, method = key
        identity = dict(budget=budget, seed=seed, method=method)
        prediction = probs.argmax(axis=1)
        predictions[key] = prediction
        encoded = 5 * y + prediction
        cm = np.bincount(encoded, minlength=25).reshape(5, 5)
        scores[key] = {**identity, **{name: value.item() if np.isfinite(value) else None
                                    for name, value in metric_values(cm).items()}}
        confusion.extend({**identity, "actual": a, "predicted": p, "count": cm[a, p]}
                         for a in range(5) for p in range(5))
        boot_cm = np.bincount((encoded[draws] + offsets).ravel(),
                              minlength=2000 * 25).reshape(-1, 5, 5)
        boot = metric_values(boot_cm)
        samples[key] = np.array([boot[name] for name in BOOT_METRICS])

    def key_for(budget, seed, method):
        if method == "FullA0":
            return 100, 17, "A0"
        if budget == 100 and method in ("A0", "A1"):
            seed = 17
        return budget, seed, method

    metrics = tuple(metric_values(np.diag(COUNTS)))
    seed_rows, pair_summary, pair_decisions, curve, decisions, costs = [], [], [], [], [], []
    full = scores[100, 17, "A0"]
    if full["correct"] != 351:
        raise ValueError("Frozen full-label A0 reference must score 351/421")

    for budget, n in BUDGETS.items():
        methods = (*METHODS, "RawT5") if budget in (10, 40) else METHODS
        for method in methods:
            identity = dict(budget=budget, method=method)
            group = [row for key, row in scores.items() if key[0] == budget and key[2] == method]
            curve.extend(_summaries(identity, group, metrics))

        for left, right in (*PAIRS, *RAW_PAIRS) if budget in (10, 40) else PAIRS:
            identity = dict(budget=budget, left=left, right=right)
            seeds = SEEDS[:1] if budget == 100 and left == "A1" else SEEDS
            left_rows, right_rows, rows, bootstrap = [], [], [], []
            for seed in seeds:
                a = key_for(budget, seed, left)
                b = key_for(budget, seed, right)
                first, second = scores[a], scores[b]
                left_rows.append(first)
                right_rows.append(second)
                good_left = predictions[a] == y
                good_right = predictions[b] == y
                rescued = good_left & ~good_right
                spoiled = good_right & ~good_left
                row = {**identity, "seed": seed, "left_seed": a[1], "right_seed": b[1],
                       "rescued": int(rescued.sum()), "spoiled": int(spoiled.sum())}
                for grade in range(5):
                    row[f"rescued_{grade}"] = int((rescued & (y == grade)).sum())
                    row[f"spoiled_{grade}"] = int((spoiled & (y == grade)).sum())
                for name in metrics:
                    u, v = first[name], second[name]
                    row[f"left_{name}"], row[f"right_{name}"] = u, v
                    row[name] = u - v if u is not None and v is not None else None
                if row["correct"] != row["rescued"] - row["spoiled"]:
                    raise RuntimeError("Paired correctness totals disagree")
                bootstrap.append(samples[a] - samples[b])
                rows.append(row)
            wins = sum(row["correct"] > 0 for row in rows)
            losses = sum(row["correct"] < 0 for row in rows)
            net = sum(row["correct"] for row in rows)
            quality = bool(_quality(left_rows, right_rows)) if budget < 100 else None
            pair_decisions.append({**identity, "wins": wins, "ties": len(rows) - wins - losses,
                                   "losses": losses, "net_correct": net, "quality": quality,
                                   "stable_win": (quality and wins >= 2 and net >= 13) if budget < 100 else None})
            seed_rows.extend(rows)
            intervals = dict(zip(BOOT_METRICS,
                                 np.quantile(np.mean(bootstrap, axis=0), [.025, .975],
                                             axis=1).T))
            for row in _summaries(identity, rows, metrics):
                if row["metric"] in intervals:
                    row["ci_low"], row["ci_high"] = intervals[row["metric"]]
                pair_summary.append(row)

        baseline = [scores[key_for(budget, seed, "A0")] for seed in SEEDS]
        for method in ("A0", "T5", "RawT5") if budget in (10, 40) else ("A0", "T5"):
            seeds = SEEDS[:1] if budget == 100 and method == "A0" else SEEDS
            group = [scores[key_for(budget, seed, method)] for seed in seeds]
            decision = _decision(method, budget, group, baseline[:len(seeds)])
            denominator = (351 * len(baseline) - sum(row["correct"] for row in baseline)) / (421 * len(baseline))
            decision["gap_to_full_a0"] = (sum(row["correct"] for row in group) - 351 * len(group)) / (421 * len(group))
            decision["gap_closed_percent"] = (float(100 * decision["accuracy_delta"] /
                                                    denominator) if denominator > 0 else None)
            decisions.append(decision)
        costs.append(dict(budget=budget, train_labeled=n, val_labeled=421,
                          total_labeled=n + 421, train_label_reduction=1 - n / 2383,
                          total_label_reduction=1 - (n + 421) / 2804, ssl_images=4167,
                          ssl_train_overlap=2383, ssl_additional_images=1784))

    first = {m: next((d["budget"] for d in decisions if d["method"] == m and d["catch_up"]),
                     None) for m in ("A0", "T5")}
    eligible = next((d["budget"] for d in decisions if d["method"] == "T5"
                     and d["catch_up"] and d["advance"]), None)
    t5_budget = first["T5"]
    low_catch = t5_budget is not None and t5_budget < 100
    stage8_budget = t5_budget if low_catch else 40
    stage8 = next(d for d in decisions if d["method"] == "T5" and d["budget"] == stage8_budget)

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    _write(out, "metrics", list(scores.values()))
    _write(out, "confusion", confusion)
    _write(out, "curve", curve)
    _write(out, "paired_seeds", seed_rows)
    _write(out, "paired_summary", pair_summary)
    _write(out, "paired_decisions", pair_decisions)
    _write(out, "decisions", [{**d, "seed_catch_up": "|".join(
        f"{seed}={int(result)}" for seed, result in d["seed_catch_up"].items())}
                              for d in decisions])
    _write(out, "label_costs", costs)
    return {"first_catch_up": first, "first_t5_catch_up_and_advance": eligible,
            "stage8_budget": stage8_budget, "stage8_fallback": not low_catch,
            "stage8_restricted": not (stage8["quality"] and stage8["advance"]),
            "stage8_accuracy_gap": stage8["accuracy"] - full["accuracy"],
            "labels_saved_vs_a0": (BUDGETS[first["A0"]] - BUDGETS[t5_budget]
                                   if low_catch and first["A0"] is not None
                                   and t5_budget < first["A0"] else None),
            "full_a0_correct": full["correct"], "full_a0_accuracy": full["accuracy"],
            "unique_labeled_train_union": 2383, "unique_labeled_with_validation_union": 2804,
            "decisions": decisions, "paired_decisions": pair_decisions}



def tests():
    """Exercise the scorer using only synthetic rows and temporary reports."""
    import json
    from tempfile import TemporaryDirectory

    y = np.repeat(np.arange(5), COUNTS)
    perfect = np.eye(5)[y]
    tied = np.full((421, 5), .2)
    full = perfect.copy()
    full[216:286] = np.eye(5)[0]
    values = {(b, s, m): tied for b in BUDGETS for m in METHODS
              for s in (SEEDS[:1] if b == 100 and m in ("A0", "A1") else SEEDS)}
    values.update({(b, s, "RawT5"): tied for b in (10, 40) for s in SEEDS})
    values[100, 17, "A0"] = full
    for seed in SEEDS:
        values[20, seed, "T5"] = perfect
    with TemporaryDirectory(dir=Path(__file__).resolve().parent) as scratch:
        result = evaluate(y, values, scratch)
        assert result["first_catch_up"] == {"A0": 100, "T5": 20}
        assert result["first_t5_catch_up_and_advance"] == 20
        assert result["stage8_budget"] == 20 and not result["stage8_restricted"]
        assert result["labels_saved_vs_a0"] == 1907
        json.dumps(result, allow_nan=False)
        for seed in SEEDS:
            values[20, seed, "T5"] = tied
        result = evaluate(y, values, scratch)
        assert result["stage8_budget"] == 40 and result["stage8_fallback"]
        for invalid in (np.full((421, 5), np.nan), -tied, tied / 2):
            values[5, 17, "T5"] = invalid
            try:
                evaluate(y, values, scratch)
            except ValueError as err:
                assert str(err).startswith("Invalid probabilities")
            else:
                raise AssertionError("Invalid probabilities accepted")
        del values[5, 17, "T5"]
        try:
            evaluate(y, values, scratch)
        except ValueError as err:
            assert "matrix" in str(err)
        else:
            raise AssertionError("Missing group accepted")
