"""Independently verify Stage 7 aggregate exports from in-memory inputs."""
import csv
import math
from pathlib import Path
from statistics import mean, stdev

import numpy as np

SEEDS = (17, 42, 2026)
BUDGETS = {5: 119, 10: 238, 20: 476, 40: 953, 100: 2383}
METHODS = ("A0", "A1", "C-Match", "D-Mean", "T0", "T2", "T2c", "T5")
COMPARISONS = (("A1", "A0"), ("T0", "A1"), ("T0", "C-Match"), ("T0", "D-Mean"),
               ("T2", "T0"), ("T2c", "T2"), ("T5", "T2"), ("T5", "T2c"),
               ("T5", "A0"), ("T5", "FullA0"))
RAW = (("T5", "RawT5"), ("T5", "A1"), ("RawT5", "A0"), ("RawT5", "FullA0"))
CI_METRICS = ("accuracy", "macro_f1", "recall_3")


def require(condition, context):
    if not condition:
        raise ValueError(f"Independent Stage 7 verification failed: {context}")


def equal(got, want, context):
    if want is None or isinstance(want, (bool, str)):
        require(got == ("" if want is None else str(want)), context)
    elif isinstance(want, (int, np.integer)):
        require(float(got) == want, context)
    else:
        require(math.isclose(float(got), want, rel_tol=0, abs_tol=1e-6), context)


def read_rows(out, name, keys):
    result = {}
    with (out / f"val_{name}.csv").open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            identity = tuple(row[k] for k in keys)
            require(identity not in result, (name, identity, "duplicate row"))
            result[identity] = row
    return result


def check_row(table, identity, expected):
    key = tuple(map(str, identity))
    require(key in table, (key, "missing row"))
    row = table.pop(key)
    for field, value in expected.items():
        require(field in row, (key, field, "missing field"))
        if field in ("min_seeds", "max_seeds") and isinstance(value, tuple):
            actual = row[field].split("|") if row[field] else []
            near = set(value)
            require(bool(actual) and len(actual) == len(set(actual))
                    and set(actual) <= near,
                    (key, field, actual, value))
        else:
            equal(row[field], value, (key, field, row[field], value))


def scores(y, prediction):
    matrix = np.zeros((5, 5), dtype=int)
    for actual, given in zip(y, prediction):
        matrix[actual, given] += 1
    count = len(y)
    hit = int(np.count_nonzero(y == prediction))
    result = dict(accuracy=hit / count, correct=hit,
                  severe_errors=int(np.count_nonzero(abs(y - prediction) > 1)))
    result["qwk"] = None
    denominator = np.var(y) + np.var(prediction) + (np.mean(y) - np.mean(prediction)) ** 2
    if denominator > 0:
        result["qwk"] = 1 - np.mean((y - prediction)**2) / denominator
    f1 = []
    for grade in range(5):
        gold = y == grade
        pred = prediction == grade
        n, m, k = int(gold.sum()), int(pred.sum()), int((gold & pred).sum())
        precision, recall = k / max(m, 1), k / max(n, 1)
        result.update({f"precision_{grade}": precision, f"recall_{grade}": recall,
                       f"hits_{grade}": k, f"true_{grade}": n, f"predicted_{grade}": m})
        f1.append(2 * precision * recall / (precision + recall) if precision + recall else 0)
    result["macro_f1"] = mean(f1)
    for grade in (1, 3, 4):
        result[f"errors_{grade}_to_2"] = matrix[grade, 2]
        result[f"errors_2_to_{grade}"] = matrix[2, grade]
    return result, matrix


def resampled_metrics(y, prediction, sample_indices):
    selected = prediction[sample_indices]
    truth = y[sample_indices]
    correct = selected == truth
    hits, supports = [], []
    for grade in range(5):
        hits.append((correct & (truth == grade)).sum(axis=1))
        supports.append((selected == grade).sum(axis=1) + (truth == grade).sum(axis=1))
    return np.column_stack((correct.mean(1), (2 * np.asarray(hits) / supports).mean(0),
                            hits[3] / np.count_nonzero(y == 3)))


def summary(items):
    available = [(seed, value) for seed, value in items if value is not None]
    if not available:
        return dict(n=0, mean=None, sample_sd=None, min=None, max=None,
                    min_seeds="", max_seeds="")
    values = [float(value) for _, value in available]
    lo, hi = min(values), max(values)
    def seeds_for(target):
        return tuple(str(seed) for seed, v in available if abs(v - target) <= 1e-12)
    return dict(n=len(values), mean=mean(values), sample_sd=stdev(values) if len(values) > 1 else None,
                min=lo, max=hi, min_seeds=seeds_for(lo), max_seeds=seeds_for(hi))


def verify_results(y, values, out, decision):
    out = Path(out)
    y = np.asarray(y, dtype=int)
    require(y.shape == (421,) and np.bincount(y, minlength=5).tolist() == [216, 40, 111, 21, 33],
            "validation support")
    tables = {
        "metrics": ("budget", "seed", "method"),
        "confusion": ("budget", "seed", "method", "actual", "predicted"),
        "curve": ("budget", "method", "metric"),
        "paired_seeds": ("budget", "left", "right", "seed"),
        "paired_summary": ("budget", "left", "right", "metric"),
        "paired_decisions": ("budget", "left", "right"),
        "decisions": ("method", "budget"),
        "label_costs": ("budget",),
    }
    t = {name: read_rows(out, name, keys) for name, keys in tables.items()}
    rng = np.random.default_rng(7007)
    samples = []
    for grade in range(5):
        idx = np.where(y == grade)[0]
        samples.append(idx[rng.integers(0, len(idx), (2000, len(idx)))])
    samples = np.column_stack(samples)
    valid_keys = {(b, s, m) for b in BUDGETS for m in METHODS
                  for s in (SEEDS[:1] if b == 100 and m in ("A0", "A1") else SEEDS)}
    valid_keys.update((b, s, "RawT5") for b in (10, 40) for s in SEEDS)
    require(set(values) == valid_keys, "expected prediction groups")
    preds, metrics, boot = {}, {}, {}
    for key in sorted(values):
        p = np.asarray(values[key])
        require(p.shape == (421, 5) and np.isfinite(p).all() and p.min() >= 0
                and np.max(np.abs(p.sum(axis=1) - 1)) <= 1e-6, (key, "probabilities"))
        pred = p.argmax(axis=1)
        preds[key] = pred
        stats, matrix = scores(y, pred)
        metrics[key] = stats
        boot[key] = resampled_metrics(y, pred, samples)
        check_row(t["metrics"], key, stats)
        for (actual, given), count in np.ndenumerate(matrix):
            check_row(t["confusion"], (*key, actual, given), dict(count=count))

    def resolve(budget, seed, method):
        if method == "FullA0":
            return (100, 17, "A0")
        return (budget, 17 if budget == 100 and method in ("A0", "A1") else seed, method)

    def quality(group, macro_delta):
        return all(min(row[f"hits_{g}"] for g in range(5)) > 0 for row in group) and macro_delta >= -.010000000001

    full = metrics[100, 17, "A0"]["correct"]
    require(full == 351, "archived full-label A0 count")
    gate_keys = {}
    pair_keys = {}
    for budget, size in BUDGETS.items():
        methods = (*METHODS, "RawT5") if budget in (10, 40) else METHODS
        for method in methods:
            group = [(key[1], stats) for key, stats in metrics.items()
                     if key[0] == budget and key[2] == method]
            for field in group[0][1]:
                check_row(t["curve"], (budget, method, field),
                          summary([(s, row[field]) for s, row in group]))

        for left, right in (*COMPARISONS, *RAW) if budget in (10, 40) else COMPARISONS:
            identity = (budget, left, right)
            by_seed = []
            for seed in SEEDS[:1] if budget == 100 and left == "A1" else SEEDS:
                a, b = resolve(budget, seed, left), resolve(budget, seed, right)
                first, second = metrics[a], metrics[b]
                diff = {field: first[field] - second[field]
                        if first[field] is not None and second[field] is not None else None
                        for field in first}
                rescued = (preds[a] == y) & (preds[b] != y)
                spoiled = (preds[a] != y) & (preds[b] == y)
                changes = dict(rescued=int(rescued.sum()), spoiled=int(spoiled.sum()))
                for grade in range(5):
                    changes[f"rescued_{grade}"] = int(rescued[y == grade].sum())
                    changes[f"spoiled_{grade}"] = int(spoiled[y == grade].sum())
                require(diff["correct"] == changes["rescued"] - changes["spoiled"], identity)
                check_row(t["paired_seeds"], (*identity, seed),
                          dict(diff, **changes, left_seed=a[1], right_seed=b[1],
                               **{f"left_{k}": v for k, v in first.items()},
                               **{f"right_{k}": v for k, v in second.items()}))
                by_seed.append((seed, first, diff, boot[a] - boot[b]))

            net = [d["correct"] for _, _, d, _ in by_seed]
            macro_delta = mean(d["macro_f1"] for _, _, d, _ in by_seed)
            eligible = quality([first for _, first, _, _ in by_seed], macro_delta) if budget < 100 else None
            wins, losses = sum(v > 0 for v in net), sum(v < 0 for v in net)
            result = dict(wins=wins, ties=net.count(0), losses=losses, net_correct=sum(net),
                          quality=eligible, stable_win=eligible and wins >= 2 and sum(net) >= 13)
            check_row(t["paired_decisions"], identity, result)
            pair_keys[identity] = result
            average = sum(draw for _, _, _, draw in by_seed) / len(by_seed)
            for field in by_seed[0][2]:
                series = [(seed, d[field]) for seed, _, d, _ in by_seed]
                result = summary(series)
                if field in CI_METRICS:
                    low, high = np.percentile(average[:, CI_METRICS.index(field)], [2.5, 97.5])
                    result.update(ci_low=low, ci_high=high)
                check_row(t["paired_summary"], (*identity, field), result)

        for method in [m for m in ("A0", "T5", "RawT5") if m in methods]:
            seeds = SEEDS[:1] if budget == 100 and method == "A0" else SEEDS
            group = [metrics[resolve(budget, s, method)] for s in seeds]
            baseline = [metrics[resolve(budget, s, "A0")] for s in seeds]
            counts = [row["correct"] for row in group]
            delta = [a - b["correct"] for a, b in zip(counts, baseline)]
            rate = 421 * len(group)
            catch = sum(counts) >= 351 * len(counts)
            macro_delta = mean(a["macro_f1"] - b["macro_f1"] for a, b in zip(group, baseline))
            qualifies = quality(group, macro_delta) if budget < 100 else None
            wins = sum(d > 0 for d in delta)
            advance = None
            local = None
            if budget < 100:
                advance = qualifies and wins >= 2 and (sum(delta) * 100 >= rate or (catch and sum(delta) > 0))
                local = not advance and macro_delta >= .019999999999 and sum(delta) * 100 >= -rate
            gap = full * len(group) - sum(row["correct"] for row in baseline)
            seed_catch_up = {str(s): n >= 351 for s, n in zip(seeds, counts)}
            result = dict(accuracy=sum(counts) / rate, accuracy_delta=sum(delta) / rate,
                          macro_f1_delta=macro_delta, catch_up=catch, quality=qualifies, wins=wins,
                          advance=advance, local_value=local,
                          gap_closed_percent=100 * sum(delta) / gap if gap > 0 else None)
            check_row(t["decisions"], (method, budget),
                      dict(result, seed_catch_up="|".join(f"{s}={int(v)}" for s, v in seed_catch_up.items())))
            gate_keys[method, budget] = dict(result, seed_catch_up=seed_catch_up)
        check_row(t["label_costs"], (budget,),
                  dict(train_labeled=size, val_labeled=421, total_labeled=size + 421,
                       train_label_reduction=(2383 - size) / 2383,
                       total_label_reduction=(2383 - size) / 2804, ssl_images=4167,
                       ssl_train_overlap=2383, ssl_additional_images=1784))

    require(all(not table for table in t.values()), "unexpected output rows")
    for name, keys, expected in [
        ("decisions", ("method", "budget"), gate_keys),
        ("paired_decisions", ("budget", "left", "right"), pair_keys),
    ]:
        rows = decision[name]
        require(len(rows) == len(expected), name)
        seen = set()
        for row in rows:
            identity = tuple(row[k] for k in keys)
            require(identity in expected and identity not in seen, identity)
            seen.add(identity)
            for field, value in expected[identity].items():
                if field == "seed_catch_up":
                    require(row[field] == value, (identity, field))
                else:
                    equal("" if row[field] is None else str(row[field]), value, (identity, field))
    first = {m: min((b for b in BUDGETS if gate_keys[m, b]["catch_up"]), default=None)
             for m in ("T5", "A0")}
    advance = min((b for b in BUDGETS if gate_keys["T5", b]["catch_up"]
                   and gate_keys["T5", b]["advance"]), default=None)
    low = first["T5"] in (5, 10, 20, 40)
    selected = first["T5"] if low else 40
    row = gate_keys["T5", selected]
    saved = (BUDGETS[first["A0"]] - BUDGETS[selected]
             if low and first["A0"] is not None and selected < first["A0"] else None)
    require(decision["first_catch_up"] == first, "first catch-up")
    for field, value in dict(first_t5_catch_up_and_advance=advance, stage8_budget=selected,
                             stage8_fallback=not low, stage8_restricted=not row["advance"],
                             stage8_accuracy_gap=row["accuracy"] - full / 421,
                             labels_saved_vs_a0=saved, full_a0_correct=full,
                             full_a0_accuracy=full / 421).items():
        got = decision[field]
        equal("" if got is None else str(got), value, field)
    return {"results": len(metrics), "paired_comparisons": len(pair_keys),
            "bootstrap_draws": len(samples), "decisions": len(gate_keys)}
