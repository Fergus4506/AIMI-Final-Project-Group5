"""Independently audit Stage 7.1 aggregate tables against saved evidence."""
import argparse
from collections import Counter, defaultdict
import csv
from decimal import Decimal
import io
import json
import math
from pathlib import Path
import statistics
from types import SimpleNamespace

from PIL import Image

from stage71_verify import digest, integrity, synthetic as fusion_tests, verify
from stage71_decisions import plot, self_test as decision_tests
from stage71_ops import check_macs

BASE = Path("artifacts/aptos_lp/stage7_1/run01")
OUT = Path("reports/aptos_linear_probe/stage7_1/run01")
OLD = OUT.parents[1] / "stage7/run01"
MODELS = tuple(f"M{i}" for i in range(9))
SEEDS = (17, 42, 2026)
COST_KEYS = ("model", "seed", "scenario", "reuse_n")
INF_KEYS = ("model", "seed", "batch", "route")
STAGES = {
    "end_to_end": {"upstream", "cache_build", "per_run"},
    "encoder_reuse": {"cache_build", "per_run"},
    "cache_reuse": {"per_run"},
}


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def key(row, fields):
    return tuple(str(row[field]) for field in fields)


def index(rows, fields):
    result = {key(row, fields): row for row in rows}
    assert len(result) == len(rows), fields
    return result


def near(actual, expected):
    assert math.isclose(float(actual), expected, rel_tol=1e-10, abs_tol=1e-10), (actual, expected)


def same(actual, expected):
    for field, value in expected.items():
        try:
            if isinstance(value, float):
                near(actual[field], value)
            else:
                assert str(actual[field]) == str(value)
        except AssertionError as error:
            raise AssertionError((field, actual[field], value)) from error


def member_keys():
    return {(m, str(s)) for m in MODELS for s in (SEEDS[:1] if m == "M1" else SEEDS)}


def gate_tests():
    fusion_tests()
    decision_tests()
    from stage7_review import validate
    import numpy as np

    ids = np.arange(421)
    validate({"a": 1}, {"a": 1}, False, ids, ids, 122)
    for run in (
        lambda: validate({"a": 1}, {"a": 1}, True, ids, ids, 122),
        lambda: check_macs({"main": 1, "omitted": 2}, SimpleNamespace(macs={"main": 1})),
        lambda: require_inventory_files(["encoder", "encoder", "head"], {"encoder", "head"}),
    ):
        try:
            run()
        except ValueError:
            continue
        raise AssertionError("Synthetic invalid input was accepted")
    image_bytes = io.BytesIO()
    image_bytes.name = "audit.png"
    assert not plot([], "deployment_mib", "Deployment size (MiB)", image_bytes)
    with Image.open(image_bytes) as image:
        image.verify()


def require_inventory_files(files, hashes):
    if len(files) != len(set(files)) or set(files) != set(hashes):
        raise ValueError("Manifest inventory repeats or omits deployment files")


def inventory(row):
    path = Path(row["manifest"])
    manifest = load(path)
    deploy = BASE / "deploy"
    files = [manifest["backbone"], *manifest["heads"]]
    recipe = manifest["recipe"]
    if recipe:
        files.append(recipe)
    require_inventory_files(files, manifest["sha256"])
    inv = manifest["tensor_inventory"]
    tensors = [*inv["backbone"].values()]
    for head in inv["heads"]:
        tensors.extend(head.values())
    if inv["recipe"]:
        tensors.append(inv["recipe"])
    return sum(t["numel"] for t in tensors), sum(t["bytes"] for t in tensors), path.stat().st_size + sum(
        (deploy / name).stat().st_size for name in files
    )


def capacity():
    rows = index(read(OUT / "capacity.csv"), ("model", "seed"))
    assert set(rows) == member_keys()
    sizes = defaultdict(list)
    for (model, _), row in rows.items():
        numel, size, disk = inventory(row)
        expected_heads = 1 if model in MODELS[:4] else 5
        assert int(row["heads"]) == expected_heads
        same(row, {
            "deployment_numel": numel, "deployment_tensor_bytes": size, "serialized_bytes": disk,
            "deployment_tensor_mib": size / 2**20, "serialized_mib": disk / 2**20,
            "serialization_overhead_bytes": disk - size, "reload_argmax_equal": True,
        })
        assert all(0 <= float(row[field]) <= 1e-6
                   for field in ("image_reload_max_abs_error", "cached_reload_max_abs_error"))
        sizes[model].append(disk)
    return {m: Decimal(max(values)) / 2**20 for m, values in sizes.items()}


def operations():
    records = index(read(OUT / "operations.csv"), ("method", "route", "component"))
    totals = {}
    for model in MODELS:
        for route in ("cached", "full"):
            total = records[model, route, "total"]
            components = [row for (m, r, c), row in records.items()
                          if (m, r) == (model, route) and c != "total"]
            scalars = Counter()
            for row in components:
                macs = int(row["macs"])
                same(row, {"trace_macs": macs, "flops": macs * 2})
                breakdown = json.loads(row["scalar_breakdown"])
                assert sum(breakdown.values()) == int(row["scalar_ops"])
                scalars.update(breakdown)
            assert dict(scalars) == json.loads(total["scalar_breakdown"])
            same(total, {
                k: sum(int(row[k]) for row in components)
                for k in ("macs", "flops", "trace_macs", "scalar_ops")
            })
            if route == "full":
                totals[model] = Decimal(total["flops"])
    assert totals["M0"] == totals["M1"] == totals["M2"]
    assert totals["M4"] == totals["M8"] and totals["M6"] == totals["M7"]
    return totals


def build_cost():
    parts = defaultdict(list)
    for row in read(OUT / "training_cost_components.csv"):
        parts[key(row, COST_KEYS[:2])].append(row)
    totals = index(read(OUT / "training_cost.csv"), COST_KEYS)
    assert set(totals) == {(*unit, scenario, str(n)) for unit in member_keys()
                           for scenario in STAGES for n in (1, 5, 10)}
    for (model, seed, scenario, n), row in totals.items():
        included = [p for p in parts[model, seed] if p["stage"] in STAGES[scenario]]
        missing = {p["component"] for p in included if p["wall_seconds"] == "N/A"}
        known = [p for p in included if p["wall_seconds"] != "N/A"]
        shared = math.fsum(float(p["wall_seconds"]) for p in known if p["stage"] != "per_run")
        marginal = math.fsum(float(p["wall_seconds"]) for p in known if p["stage"] == "per_run")
        total = shared / int(n) + marginal
        assert set(filter(None, row["missing_components"].split("|"))) == missing
        same(row, {"known_wall_seconds": total, "shared_known_seconds": shared,
                   "marginal_known_seconds": marginal, "wall_seconds": "N/A" if missing else total})
    comparisons = index(read(OUT / "training_cost_comparisons.csv"), (*COST_KEYS, "reference"))
    for (model, seed, scenario, n, ref), row in comparisons.items():
        candidate, baseline = (totals[m, seed, scenario, n] for m in (model, ref))
        known = float(candidate["known_wall_seconds"]) - float(baseline["known_wall_seconds"])
        near(row["known_subtotal_delta_seconds"], known)
        if ref == "M1":
            near(row["known_subtotal_delta_per_saved_label"], known / 1430)
        if "N/A" in (candidate["wall_seconds"], baseline["wall_seconds"]):
            assert row["ratio"] == row["delta_seconds"] == "N/A"
            continue
        cand, base = (float(item["wall_seconds"]) for item in (candidate, baseline))
        same(row, {"delta_seconds": cand - base, "ratio": cand / base,
                   "savings_pct": 100 * (1 - cand / base)})
        if ref == "M1":
            near(row["extra_seconds_per_saved_label"], (cand - base) / 1430)
    return totals


def quantile(times, q):
    ordered = sorted(times)
    position = q * (len(times) - 1)
    lo, hi = math.floor(position), math.ceil(position)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (position - lo)


def inference_keys():
    return {(m, str(s), str(b), route)
            for s in SEEDS
            for m in (MODELS if s == 17 else ("M0", "M4", "M6", "M7", "M8"))
            for b in ((1, 8, 16, 32) if s == 17 else (1, 8))
            for route in ("cached", "gpu", "e2e")}


def rounds_from_batches(identity, phase):
    model, seed, batch, route = identity
    rows = []
    for round_id in range(5):
        raw = load(BASE / "gpu" / f"{phase}_{model}_{seed}_{round_id}_{batch}_{route}.json")
        assert key(raw, INF_KEYS) == identity and raw["round"] == round_id and raw["warm"] == 30
        times = raw["times"]
        assert len(times) == 200 and all(math.isfinite(t) and t > 0 for t in times)
        assert raw["min_free"] >= 2**30 and raw["reserved"] >= raw["peak_bytes"] >= raw["resident"] > 0
        assert math.isfinite(raw["load"]) and raw["load"] > 0
        rows.append({
            "phase": phase, "p50_ms": quantile(times, .50), "p95_ms": quantile(times, .95),
            "ips": int(batch) * len(times) * 1000 / math.fsum(times),
            "amortized_ms": statistics.mean(times) / int(batch), "load_seconds": raw["load"],
            "peak_bytes": raw["peak_bytes"], "reserved_bytes": raw["reserved"],
            "resident_bytes": raw["resident"], "min_free_bytes": raw["min_free"],
        })
    return rows


def inference_stats(rows):
    result = {"phase": rows[0]["phase"]}
    for field in ("p50_ms", "p95_ms", "ips", "amortized_ms", "load_seconds"):
        values = [row[field] for row in rows]
        sd = statistics.stdev(values)
        result.update({field: statistics.median(values), field + "_min": min(values),
                       field + "_max": max(values), field + "_sd": sd,
                       field + "_cv": sd / statistics.mean(values)})
    for field in ("peak_bytes", "reserved_bytes", "resident_bytes", "min_free_bytes"):
        result[field] = (min if field == "min_free_bytes" else max)(row[field] for row in rows)
    return result


def inference():
    keys = inference_keys()
    observed = index(read(OUT / "inference.csv"), INF_KEYS)
    rounds = index(read(OUT / "inference_rounds.csv"), (*INF_KEYS, "round"))
    formal = index(read(BASE / "gpu/formal_summary.csv"), INF_KEYS)
    assert set(formal) == set(observed) == keys and len(keys) == 168
    assert set(rounds) == {(*parts, str(i)) for parts in keys for i in range(5)}
    first = {}
    for identity in keys:
        rows = rounds_from_batches(identity, "formal")
        first[identity] = rows
        summary = inference_stats(rows)
        summary["unstable"] = int(summary["p50_ms_cv"] > .10)
        same(formal[identity], summary)
    retry = {"_".join(parts[1:]) for parts in keys if formal[parts]["unstable"] == "1"}
    assert set(load(BASE / "gpu/retry.json")) == retry
    final = {}
    for identity in keys:
        use_retry = "_".join(identity[1:]) in retry
        rows = rounds_from_batches(identity, "retry") if use_retry else first[identity]
        final[identity] = inference_stats(rows)
        final[identity]["unstable"] = int(final[identity]["p50_ms_cv"] > .10)
        for round_id, row in enumerate(rows):
            same(rounds[*identity, str(round_id)], row)
    conflicts = set()
    for batch in ("1", "8"):
        fields = ("p50_ms", "p95_ms", "peak_bytes") if batch == "1" else ("peak_bytes",)
        for model in MODELS:
            ids = [(model, str(s), batch, "e2e") for s in (SEEDS if model in ("M0","M4","M6","M7","M8") else (17,))]
            for field in fields:
                ratios = [final[k][field] / final["M0", *k[1:]][field] for k in ids]
                grades = {int(v > 1.1) + int(v > 1.2) for v in ratios}
                for k in ids:
                    previous = float(formal[k][field]) / float(formal["M0", *k[1:]][field])
                    grades.add(int(previous > 1.1) + int(previous > 1.2))
                if len(grades) > 1 or any(final[k]["p50_ms_cv"] > .1 for k in ids):
                    conflicts.add((model, batch, field))
                    final[ids[0]]["unstable"] = 1
    stored = load(BASE / "gpu/conflicts.json")
    assert conflicts == {key(r, ("model", "batch", "metric")) for r in stored}
    for identity, summary in final.items():
        same(observed[identity], summary)
    return observed, retry


def decision_check(sizes, flops, build, timing):
    table = index(read(OUT / "decisions.csv"), ("model",))
    assert set(table) == {(m,) for m in MODELS}
    costs = index(read(OUT / "decisions_resources.csv"), ("model", "metric"))
    validation = read(OLD / "val_metrics.csv")
    metric_names = ("A0", "A0", "A1", "T0", "T2", "T2c", "T5", "RawT5")
    limits = (
        ("deployment_mib", "1.05", "1.10"), ("full_flops", "1.05", "1.15"),
        ("e2e_p50_ms_b1", "1.10", "1.20"), ("e2e_p95_ms_b1", "1.10", "1.20"),
        ("e2e_peak_mib_b1", "1.10", "1.20"), ("e2e_peak_mib_b8", "1.10", "1.20"),
        *((s, "2", "5") for s in STAGES),
    )
    source = {}
    for i, model in enumerate(MODELS):
        row = table[model,]
        source[model] = {"deployment_mib": sizes[model], "full_flops": flops[model]}
        for scenario in STAGES:
            totals = [build[m, s, scenario, "1"]["wall_seconds"] for m, s in sorted(member_keys()) if m == model]
            source[model][scenario] = None if "N/A" in totals else sum(map(Decimal, totals)) / len(totals)
        for name, batch, field in (
            ("e2e_p50_ms_b1", "1", "p50_ms"), ("e2e_p95_ms_b1", "1", "p95_ms"),
            ("e2e_peak_mib_b1", "1", "peak_bytes"), ("e2e_peak_mib_b8", "8", "peak_bytes"),
        ):
            report = timing[model, "17", batch, "e2e"]
            factor = 2**20 if field == "peak_bytes" else 1
            source[model][name] = None if report["unstable"] != "0" else Decimal(report[field]) / factor
        if model == "M8":
            assert row["g4"] == "pending_validation" and not row["accuracy"]
            continue
        historical = [r for r in validation if r["method"] == metric_names[i]
                      and r["budget"] == ("100" if model == "M1" else "40")]
        hits = sum(int(r["correct"]) for r in historical)
        dr = sum(int(r["hits_3"]) for r in historical)
        n = 421 * len(historical)
        same(row, {"correct": hits, "validation_predictions": n, "accuracy": hits / n, "dr3_hits": dr,
                   "macro_f1": statistics.mean(float(r["macro_f1"]) for r in historical)})
        if model == "M6":
            assert (hits, dr) == (1067, 27) and row["g4"] == "incumbent"
        if model == "M1":
            assert hits == 351 and row["g4"] == "reference"
        else:
            assert str(hits >= 1053) == row["matches_full_label_lp"]
            valid_recall = all(int(r[f"hits_{c}"]) > 0 for r in historical for c in range(5))
            ref = [r for r in validation if r["method"] == "T5" and r["budget"] == "40"]
            f1_drop = (sum(Decimal(r["macro_f1"]) for r in ref)
                       - sum(Decimal(r["macro_f1"]) for r in historical)) / 3
            qualified = hits >= 1061 and dr >= 24 and valid_recall and f1_drop <= Decimal("0.01")
            assert row["quality_gate"] == ("fail" if not qualified else "ideal" if hits >= 1064 else "acceptable")
    assert len(costs) == 81
    for model, values in source.items():
        for metric, ideal, cap in limits:
            value = values[metric]
            reference = source["M0"][metric]
            aggregate = table[model,][metric]
            if value is None:
                assert not aggregate
            else:
                near(aggregate, float(value))
            ratio = value / reference if value is not None and reference else None
            expected = ("undetermined" if ratio is None else "ideal" if ratio <= Decimal(ideal)
                        else "acceptable" if ratio <= Decimal(cap) else "review")
            assert costs[model, metric]["g3"] == expected
            for ref in ("M0", "M1", "M6"):
                base = source[ref][metric]
                record = costs[model, metric]
                if value is not None and base:
                    near(record[f"ratio_{ref}"], float(value / base))
                    near(record[f"delta_{ref}"], float(value - base))
                else:
                    assert not record[f"ratio_{ref}"]
    plots = {}
    for metric, label in (("deployment_mib", "deployment"), ("e2e_p50_ms_b1", "latency"), ("end_to_end", "build")):
        candidates = {m: (source[m][metric], Decimal(table[m,]["accuracy"]))
                      for m in MODELS if m != "M1" and source[m][metric] is not None and table[m,]["accuracy"]}
        frontier = {m for m, (cost, score) in candidates.items()
                    if not any(c <= cost and s >= score and (c, s) != (cost, score)
                               for c, s in candidates.values())}
        for m in MODELS:
            assert table[m,][f"pareto_{metric}"] == (str(m in frontier) if m in candidates else "")
        path = OUT / f"pareto_{label}.png"
        labels = {"deployment": "Deployment size (MiB)", "latency": "End-to-end batch 1 median latency (ms)",
                  "build": "From-scratch build time (s)"}
        inputs = [
            dict(table[m,], **{metric: source[m][metric]},
                 accuracy=Decimal(table[m,]["accuracy"]) if table[m,]["accuracy"] else None,
                 g3_build_estimated=table[m,]["g3_build_estimated"] == "True",
                 end_to_end_estimated=table[m,]["end_to_end_estimated"] == "True")
            for m in MODELS
        ]
        image_bytes = io.BytesIO()
        image_bytes.name = "audit.png"
        assert plot(inputs, metric, labels[label], image_bytes) == frontier
        with Image.open(path) as image, Image.open(image_bytes) as replay:
            assert image.size == (1250, 720) and image.format == "PNG"
            assert image.tobytes() == replay.tobytes()
        plots[label] = {"frontier": sorted(frontier), "sha256": digest(path)}
    return plots


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pre", action="store_true", help="Audit pre-measurement evidence")
    args = parser.parse_args()
    gate_tests()
    audit = BASE / "audit"
    old = load(audit / "g0.json")
    verify(old["documents"])
    assert all(old[k] == v for k, v in integrity().items())
    sizes = capacity()
    flops = operations()
    build = build_cost()
    evidence = {"capacity_models": len(sizes), "operation_models": len(flops), "cost_scenarios": len(build)}
    if not args.pre:
        timing, retry = inference()
        evidence.update(inference_groups=len(timing), inference_rounds=5 * len(timing),
                        retries=sorted(retry), plots=decision_check(sizes, flops, build, timing))
    output = audit / ("qa_pre.json" if args.pre else "qa.json")
    output.write_text(json.dumps(evidence, indent=2) + "\n", encoding="utf-8")
    print("Independent Stage 7.1 audit passed", evidence)


if __name__ == "__main__":
    main()
