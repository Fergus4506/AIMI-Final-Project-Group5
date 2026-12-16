"""Account for training wall time using historical receipts and training-only CPU replay."""
import csv
import hashlib
import json
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from stage66_fusion import estimate, _mix, _normalize, _softmax, EPS

BASE = Path("artifacts/aptos_lp")
OLD = BASE / "stage7/run01"
LOCAL = BASE / "stage7_1/run01/cost"
REPORT = Path("reports/aptos_linear_probe/stage7_1/run01")
NA = "N/A"
SEEDS = (17, 42, 2026)
MODELS = {
    "M0": ("A0", 40, "LP"), "M1": ("A0", 100, "LP"),
    "M2": ("A1", 40, "LP"), "M3": ("A1", 40, "T0"),
    "M4": ("A1", 40, "T2"), "M5": ("A1", 40, "T2c"),
    "M6": ("A1", 40, "T5"), "M7": ("A0", 40, "T5"),
    "M8": ("A0", 40, "T2"),
}
SOURCE_HASHES = {}
CACHE_SECONDS = {}


def track(path):
    if path not in SOURCE_HASHES:
        with path.open("rb") as stream:
            SOURCE_HASHES[path] = hashlib.file_digest(stream, "sha256").hexdigest()
    return path


def read(path):
    return json.loads(track(path).read_text(encoding="utf-8"))


def timing(operation):
    operation()
    samples = []
    for _ in range(7):
        start = perf_counter()
        operation()
        samples.append(perf_counter() - start)
    return samples


def pooled(arm, seed):
    if arm == "A1":
        path = BASE / f"stage6_6/run01/folds/40/{seed}/D-Count/train.npz"
        with np.load(track(path), allow_pickle=False) as saved:
            return saved["pooled"], saved["y"], path
    path = OLD / f"fit/A0/40/{seed}/D-Count/scores.npz"
    with np.load(track(path), allow_pickle=False) as scores:
        result = scores["pooled"]
    with np.load(track(OLD / f"data/A0/40/{seed}/train.npz"), allow_pickle=False) as labels:
        return result, labels["y"], path


def cache_loading(arm, token):
    key = arm, token
    if key not in CACHE_SECONDS:
        if token:
            path = (BASE / "stage6_4/run01" if arm == "A1" else OLD / "A0") / "tokens/train.npy"
            matrix = np.load(path, mmap_mode="r", allow_pickle=False)
            assert len(matrix) == 2383
            # Repeat 64-row probes across the training-only token cache.
            # Batchwise copies keep the benchmark below 10 MiB of copied data.
            samples = []
            offsets = np.linspace(0, len(matrix) - 8, 8, dtype=int)
            for _ in range(4):
                start = perf_counter()
                for offset in offsets:
                    matrix[offset:offset + 8].copy()
                samples.append((perf_counter() - start) * len(matrix) / 64)
        else:
            path = (BASE / "stage6/run01/A1/features.npz" if arm == "A1"
                    else BASE / "pilot_import/stage4/aptos_reference.npz")
            def load():
                with np.load(path, allow_pickle=False) as archive:
                    archive["features"][:2383].copy()
            samples = timing(load)
        CACHE_SECONDS[key] = path, samples
    return CACHE_SECONDS[key]


def export_timing(size):
    # Represent the file I/O, reload and digest of a deployment payload.
    # Tensor construction and framework serialization depend on the target.
    payload = bytes(size)
    LOCAL.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=LOCAL) as folder:
        path = Path(folder) / "export.bin"

        def round_trip():
            path.write_bytes(payload)
            hashlib.sha256(path.read_bytes()).digest()

        return timing(round_trip)


def costs(model, arm, budget, method, seed, raw_samples):
    token = method != "LP"
    oof = method in {"T2c", "T5"}
    rows = []

    def add(component, stage, resource, seconds, evidence, source, scope):
        rows.append(dict(model=model, arm=arm, budget=budget, seed=seed, method=method,
                         component=component, stage=stage, resource=resource, wall_seconds=seconds,
                         cpu_seconds=NA, gpu_seconds=NA, evidence=evidence,
                         source=str(source).replace(chr(92), "/"), scope=scope,
                         observed_min_seconds=NA, observed_max_seconds=NA))

    pool_source = BASE / "stage6/run01/cache.json"
    pool = read(pool_source)
    assert pool["count"] == 4167
    image_count = 2383 if budget == 100 else 953
    train_decode = pool["seconds"] * image_count / 4167
    if arm == "A1":
        source = "docs/aptos_linear_probe/21_stage6_record.md"
        track(Path(source))
        epoch_path = BASE / "stage6/run01/A1/final.json"
        epoch_seconds = read(epoch_path)["seconds"]
        add("distillation_training", "upstream", "mixed", 2113.41, "historical", source,
            f"20 epochs, {epoch_seconds:.2f} s on epoch clocks; remaining wall clock includes initial I/O and audits. "
            "Excluded the separately reported post-distillation evaluation.")
        add("distillation_additional_pixel_cache", "upstream", "CPU", pool["seconds"] - train_decode,
            "estimate", pool_source, "3214/4167 share of the 885.31 s pixel-cache build, covering the "
            "1430 remaining training images and 1784 external images. The overlapping 953 are counted downstream once.")

    add("original_image_decode_and_preprocessing", "cache_build", "CPU", train_decode, "estimate",
        pool_source, f"{image_count}/4167 share of historical decode, resize, verification, and disk writing.")
    extraction_source = (
        BASE / "stage6_4/run01/tokens/audit.json" if arm == "A1" and token else
        OLD / "A0/tokens/audit.json" if token else BASE / "stage6/run01/A1/extract.json"
    )
    extraction = read(extraction_source)["seconds"] * image_count / 2804
    add("global_and_local_extraction" if token else "global_extraction",
        "cache_build", "mixed", extraction, "estimate", extraction_source,
        f"{image_count}/2804 of historical train+development mixed wall clock; fixed overhead and I/O do not scale exactly. "
        "A0 LP uses identical A1 encoder architecture as proxy. Global pooling and local tokens share one encoder pass.")
    cache_path, cache_samples = cache_loading(arm, token)
    raw_samples[f"{arm}/{'token' if token else 'global'}/cache_loading"] = cache_samples
    cache_samples = [value * image_count / 2383 for value in cache_samples]
    add("selected_training_cache_load", "per_run", "CPU", median(cache_samples[1:]), "cpu_proxy",
        cache_path, f"Repeated 64-row probes scaled to {image_count} rows for tokens; whole-member global reads "
        f"prorated to {image_count}/2383. Assumes a cache indexed or built for the required subset. "
        "Point estimate excludes first touch. Bounds include observed first touch, which may overstate sequential disk reads."
        " Host-to-GPU transfer and allocation omitted.")
    rows[-1].update(observed_min_seconds=min(cache_samples), observed_max_seconds=max(cache_samples))

    if not token:
        path = OLD / f"lp/{arm}/{budget}/{seed}/fit.json"
        trials = read(path)["candidates"]
        assert tuple(t["C"] for t in trials) == (.01, .1, 1., 10.)
        add("lp_four_c_candidates_and_scoring", "per_run", "CPU", sum(t["seconds"] for t in trials),
            "historical", path, "Includes unlabeled development scoring; single-trial fit and scoring not separable.")
        values = export_timing(path.with_name("weights.npy").stat().st_size)
        raw_samples[f"{model}/{seed}/export"] = values
        add("lp_candidate_export", "per_run", "CPU", median(values), "cpu_proxy", path,
            "Toy payload uses actual candidate artifact size; write, reload and digest. Selection is a fixed preselected C.")
        rows[-1].update(observed_min_seconds=min(values), observed_max_seconds=max(values))
        return rows

    audit_path = OLD / f"fit/A0/40/{seed}/D-Count/audit.json"
    audit = read(audit_path)
    final = next(f["seconds"] for f in audit["fits"] if f["fit"] == "final")
    outer = sum(f["seconds"] for f in audit["fits"] if f["fit"] != "final")
    evidence = "estimate" if arm == "A1" else "historical"
    add("final_100_epoch_trajectory", "per_run", "mixed", final, evidence, audit_path,
        "One training trajectory; includes periodic checkpoints and replay; historical final replay scores unlabeled development."
        + (" Matched A0 40% seed proxy for historical A1." if arm == "A1" else ""))
    if oof:
        add("five_outer_trajectories", "per_run", "mixed", outer, evidence, audit_path,
            "Five training-only held-out scoring trajectories. A1 proxy omits historical nested stage-6.5 recipe selection.")
    if arm == "A0":
        receipt = OLD / f"data/A0/40/{seed}/receipt.json"
        fraction = 1 if oof else 5 / 20
        add("gamma_and_fold_recipe_selection", "per_run", "CPU",
            read(receipt)["seconds"] * fraction, "historical" if oof else "estimate", receipt,
            "A0 selection clock covers five outer groups with three inner folds and one final group with five inner folds. "
            "Final-only prorates 5/20 by fit count; individual fold sizes and solver iterations vary.")
    else:
        receipt = BASE / f"stage6_4/run01/A/40/{seed}/selection.json"
        groups = read(receipt)["folds"]
        selected = groups if oof else groups[-1:]
        assert len(groups) == 6
        duration = sum(fit["seconds"] for group in selected for fit in group["fits"] if fit["inner"] >= 0)
        add("gamma_and_fold_recipe_selection", "per_run", "CPU", duration, "historical", receipt,
            "Stage 6.4 inner fit and scoring clocks for the applicable A1 A-Safe groups. "
            "Historical bookkeeping and unused recipe refits excluded.")

    probabilities, labels, path = pooled(arm, seed)
    P = np.asarray(probabilities, dtype=np.float64)
    if oof:
        fitted = estimate(P, labels, 100)
        values = timing(lambda: estimate(P, labels, 100))
        raw_samples[f"{model}/{seed}/oof_parameter_fit"] = values
        add("oof_parameter_fit", "per_run", "CPU", median(values), "cpu_replay", path,
            "Training-only pooled OOF. Benchmarks production estimate including both temperature and weight calculations.")
        rows[-1].update(observed_min_seconds=min(values), observed_max_seconds=max(values))
        if method == "T5":
            weights = np.asarray(fitted["w"])
            combine = lambda: _mix(P, weights)
        else:
            temperature = np.asarray(fitted["temperatures"])
            combine = lambda: _normalize(_softmax(np.log(np.maximum(P, EPS)) / temperature[:, None]).mean(1))
    elif method == "T0":
        combine = lambda: P[:, -1]
    else:
        combine = lambda: _normalize(P.mean(1))
    values = timing(combine)
    raw_samples[f"{model}/{seed}/fusion"] = values
    add("fusion", "per_run", "CPU", median(values), "cpu_replay", path,
        "953 archived training rows; preexisting probabilities isolate fusion arithmetic.")
    rows[-1].update(observed_min_seconds=min(values), observed_max_seconds=max(values))
    count = 1 if method == "T0" else 5
    directory = audit_path.parent / "final"
    payload_size = sum(path.stat().st_size for path in
                       [directory / f"{epoch}.pth" for epoch in (10, 20, 30, 50, 100)[-count:]])
    values = export_timing(payload_size)
    raw_samples[f"{model}/{seed}/export"] = values
    add("deployment_export_and_checks", "per_run", "CPU", median(values), "cpu_proxy", directory,
        "Write, reload and digest representative bytes; full checkpoint includes metadata. "
        "Framework serialization and prediction replay are covered in trajectory timings.")
    rows[-1].update(observed_min_seconds=min(values), observed_max_seconds=max(values))
    return rows


def table(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def main():
    components, totals, paired, samples = [], [], [], {}
    scenarios = {
        "end_to_end": {"upstream", "cache_build", "per_run"},
        "encoder_reuse": {"cache_build", "per_run"},
        "cache_reuse": {"per_run"},
    }
    for model, (arm, budget, method) in MODELS.items():
        for seed in (17,) if budget == 100 else SEEDS:
            parts = costs(model, arm, budget, method, seed, samples)
            components.extend(parts)
            for scenario, stages in scenarios.items():
                selected = [part for part in parts if part["stage"] in stages]
                missing = [part["component"] for part in selected if part["wall_seconds"] == NA]
                for n in (1, 5, 10):
                    shared = sum(part["wall_seconds"] for part in selected
                                 if part["stage"] != "per_run" and part["wall_seconds"] != NA)
                    marginal = sum(part["wall_seconds"] for part in selected
                                   if part["stage"] == "per_run" and part["wall_seconds"] != NA)
                    cost = shared / n + marginal
                    low_delta, high_delta = (
                        sum(part[field] - part["wall_seconds"] for part in selected if part[field] != NA)
                        for field in ("observed_min_seconds", "observed_max_seconds")
                    )
                    totals.append(dict(model=model, seed=seed, scenario=scenario, reuse_n=n,
                                       wall_seconds=NA if missing else cost, known_wall_seconds=cost,
                                       shared_known_seconds=shared, marginal_known_seconds=marginal,
                                       observed_cpu_sensitivity_low_seconds=cost + low_delta,
                                       observed_cpu_sensitivity_high_seconds=cost + high_delta,
                                       missing_components="|".join(missing),
                                       confidence="incomplete" if missing else "estimated"))
    index = {(r["model"], r["seed"], r["scenario"], r["reuse_n"]): r for r in totals}
    for current in totals:
        model, seed, scenario, n = (current[k] for k in ("model", "seed", "scenario", "reuse_n"))
        for reference in ("M0", "M1", "M6"):
            if reference == model or (reference, seed, scenario, n) not in index:
                continue
            baseline = index[reference, seed, scenario, n]
            numerator, denominator = current["wall_seconds"], baseline["wall_seconds"]
            known_delta = current["known_wall_seconds"] - baseline["known_wall_seconds"]
            full = numerator != NA and denominator != NA and denominator > 0
            paired.append(dict(model=model, reference=reference, seed=seed, scenario=scenario, reuse_n=n,
                               delta_seconds=numerator-denominator if full else NA,
                               ratio=numerator/denominator if full else NA,
                               savings_pct=100*(1-numerator/denominator) if full else NA,
                               extra_seconds_per_saved_label=(numerator-denominator)/1430
                               if full and reference == "M1" else NA,
                               known_subtotal_delta_seconds=known_delta,
                               known_subtotal_delta_per_saved_label=known_delta/1430 if reference == "M1" else NA,
                               confidence="estimated" if full else "incomplete"))
    assert len(totals) == 225 and all(row["known_wall_seconds"] > 0 for row in totals)
    table(REPORT / "training_cost.csv", totals)
    table(REPORT / "training_cost_components.csv", components)
    table(REPORT / "training_cost_comparisons.csv", paired)
    LOCAL.mkdir(parents=True, exist_ok=True)
    (LOCAL / "evidence.json").write_text(json.dumps({
        "inputs_sha256": {path.as_posix(): value for path, value in SOURCE_HASHES.items()},
        "cpu_replay_wall_seconds": samples,
        "device_time": "Historical evidence is synchronized/elapsed wall time; CPU time and GPU kernel time are undifferentiated.",
        "reuse": "Existing cache skips extraction and upstream work; encoder reuse skips upstream work. Shared cost divided by N, marginal retained.",
        "optional_controls": "An exploratory cost-only attempt replayed fixed E2/E3 checkpoint means on archived training OOF arrays. It was discarded from decision tables. No fresh fit, validation evaluation or test access occurred. E1 and E4 duplicate M3 and M4.",
        "uncertainty": "Observed CPU ranges show sensitivity to CPU replay and disk state only. Historical training proxies and allocation by image or fit counts carry unquantified systematic error, and transport to GPU was not measured.",
        "quotient_policy": "Missing totals suppress full ratios. Known subtotal differences are descriptive only.",
    }, indent=2) + "\n", encoding="utf-8")
    assert all(row["wall_seconds"] != NA for row in totals)
    print(f"{len(totals)} scenario rows, {len(components)} components, {len(paired)} comparisons")


if __name__ == "__main__":
    main()
