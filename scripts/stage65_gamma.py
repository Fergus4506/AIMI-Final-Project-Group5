"""Stage 6.5 inner-subtrain A-Safe gamma selection on frozen training vectors."""
import json
import os
import shutil
import sys
from collections import Counter
from fractions import Fraction
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from stage64_a import (BASE, SRC, FEATURES, GROUPS, GRID, audit, choose,
                       class_weights, fit, memory, metrics, read, save, sha,
                       stratified, synthetic)

RUN = BASE / "stage6_5/run01/gamma"
FEATURE_SHA = "2296d609116fdd9f4a42d36ac2c8039789f684b820d1a4bc535ddedaba948e49"


def digest(a):
    return sha256(a.tobytes()).hexdigest()


def splits(y, folds, seed, k):
    assert y.shape == folds.shape and np.isin(y, np.arange(5)).all()
    assert set(folds) == set(range(5)) and 0 <= k < 5
    outer = np.flatnonzero(folds != k)
    inner = stratified(y[outer], seed + k, 3)
    for j in range(3):
        yield j, outer[inner != j], outer[inner == j]


def select(x, y, seed):
    start = perf_counter()
    assert len(x) == len(y) and np.isfinite(x).all() and np.isin(y, np.arange(5)).all()
    inner = stratified(y, seed, 3)
    fits, candidates, results = [], [], {}
    for gamma, c in GRID:
        merged = np.full((len(y), 5), np.nan)
        for j in range(3):
            held = inner == j
            started = perf_counter()
            merged[held], _, row = fit(x[~held], y[~held], x[held], gamma, c)
            fits.append(dict(fold=j, gamma=gamma, C=c, seconds=perf_counter() - started, **row))
        hits, f1, tp = results[gamma, c] = metrics(y, merged)
        candidates.append(dict(gamma=gamma, C=c, hits=hits, macro_f1=float(f1),
                               exact_macro_f1=[f1.numerator, f1.denominator], hits_by_grade=tp,
                               oof_sha256=digest(merged)))
    choices, fallback = choose(results)
    return dict(search_seed=seed, search_folds=inner.tolist(), labels=y.tolist(),
                candidates=candidates, fits=fits, selected=list(choices["A-Safe"]),
                safe_fallback=fallback, seconds=perf_counter() - start, peak_MiB=memory())


def verify(record):
    y = np.asarray(record["labels"], dtype=np.int64)
    inner = stratified(y, record["search_seed"], 3)
    assert inner.tolist() == record["search_folds"]
    results = {}
    assert [(r["gamma"], r["C"]) for r in record["candidates"]] == list(GRID)
    assert [(r["gamma"], r["C"], r["fold"]) for r in record["fits"]] == [
        (gamma, c, j) for gamma, c in GRID for j in range(3)]
    for candidate in record["candidates"]:
        f1 = Fraction(*candidate["exact_macro_f1"])
        assert candidate["macro_f1"] == float(f1)
        results[candidate["gamma"], candidate["C"]] = (
            candidate["hits"], f1, candidate["hits_by_grade"])
    choices, fallback = choose(results)
    assert record["selected"] == list(choices["A-Safe"]) and record["safe_fallback"] == fallback
    for row in record["fits"]:
        counts, weights = class_weights(y[inner != row["fold"]], row["gamma"])
        assert counts.tolist() == row["counts"]
        np.testing.assert_allclose(weights, row["class_weights"], rtol=0, atol=1e-12)
    return float(record["selected"][0])


def path_for(budget, seed, k, j):
    return RUN / str(budget) / str(seed) / f"{k}-{j}.json"


@lru_cache(maxsize=None)
def get_gamma(budget, seed, k, j):
    path = path_for(budget, seed, k, j)
    if not path.is_file():
        raise FileNotFoundError(path)
    assert sha(path) == read(path.with_suffix(".sha.json"))["sha256"]
    record = read(path)
    assert record["key"] == [budget, seed, k, j]
    assert record["search_seed"] == seed + 100 + 3*k + j
    return verify(record)


def perturbation():
    y = np.repeat(np.arange(5), [16, 18, 20, 22, 24])
    x = np.random.default_rng(65).normal(size=(len(y), 4))
    folds = stratified(y, 65, 5)
    j, tr, held = next(splits(y, folds, 65, 0))
    changed = y.copy()
    changed[held] = (changed[held] + 1) % 5
    one = select(x[tr], y[tr], 165+j)
    two = select(x[tr], changed[tr], 165+j)
    for record in (one, two):
        record.pop("seconds")
        record.pop("peak_MiB")
        for row in record["fits"]:
            row.pop("seconds")
    assert one == two
    return dict(held_labels_changed=len(held), selected=one["selected"],
                identical_selection_fits_and_oof_hashes=True)


def run(calibrate_only=False):
    assert __debug__ and Path(sys.prefix).resolve() == Path(".venv").resolve()
    assert Path.cwd() == Path(__file__).resolve().parents[1]
    assert torch.get_num_threads() == 1 and os.environ["CUDA_VISIBLE_DEVICES"] == "-1"
    torch.set_num_interop_threads(1)
    RUN.mkdir(parents=True, exist_ok=True)
    assert sha(FEATURES) == FEATURE_SHA
    with np.load(FEATURES, allow_pickle=False) as data:
        ids, features = data["image_ids"][:2383], data["features"][:2383]
    assert len(set(ids)) == 2383 and features.shape == (2383, 384)
    index = {key: i for i, key in enumerate(ids)}
    locks = tuple(read(SRC / name) for name in ("locked.json", "sealed.json"))
    started = perf_counter()
    selected = Counter()
    done = fallback = 0
    calibration = RUN / "calibration.json"
    for budget, seed in GROUPS:
        audit(budget, seed, locks)
        source = SRC / str(budget) / str(seed) / "base.npz"
        with np.load(source, allow_pickle=False) as data:
            y, folds = data["y"], data["folds"]
            train_ids = data["ids"][:len(y)]
        x = features[[index[key] for key in train_ids]]
        for k in range(5):
            parts = list(splits(y, folds, seed, k))
            np.testing.assert_array_equal(np.sort(np.concatenate([p[2] for p in parts])),
                                          np.flatnonzero(folds != k))
            for j, tr, held in parts:
                np.testing.assert_array_equal(np.sort(np.r_[tr, held]), np.flatnonzero(folds != k))
                sub_seed = seed + 100 + 3*k + j
                key = [budget, seed, k, j]
                if not calibration.exists():
                    timing = select(x[tr], y[tr], sub_seed)
                    verify(timing)
                    save(calibration, dict(key=key, seconds=timing["seconds"],
                                           linear_projection_seconds=90*timing["seconds"],
                                           peak_MiB=timing["peak_MiB"],
                                           free_bytes=shutil.disk_usage(RUN).free,
                                           threads=torch.get_num_threads(), python=sys.version,
                                           torch=torch.__version__, numpy=np.__version__,
                                           feature_sha256=FEATURE_SHA))
                    print("calibration", key, timing["seconds"], flush=True)
                assert read(calibration)["linear_projection_seconds"] <= 12*3600
                if calibrate_only:
                    return
                path = path_for(*key)
                if not path.exists():
                    record = select(x[tr], y[tr], sub_seed)
                    record.update(key=key, rows=tr.tolist(), held_rows=held.tolist(),
                                  rows_sha256=digest(tr), train_ids_sha256=digest(train_ids[tr]),
                                  base_sha256=locks[1][str(source)], feature_sha256=FEATURE_SHA)
                    verify(record)
                    path.parent.mkdir(parents=True, exist_ok=True)
                    save(path, record)
                    save(path.with_suffix(".sha.json"), dict(sha256=sha(path)))
                gamma = get_gamma(*key)
                record = read(path)
                assert record["rows_sha256"] == digest(tr)
                assert record["held_rows"] == held.tolist()
                assert record["train_ids_sha256"] == digest(train_ids[tr])
                selected[gamma] += 1
                fallback += record["safe_fallback"]
                done += 1
                print("gamma", done, key, gamma, record["seconds"], flush=True)
    assert done == 90
    check = perturbation()
    tests = synthetic()
    assert all(test["gradient_error"] <= 1e-12 for test in tests)
    save(RUN / "summary.json", dict(searches=done, candidate_fits=done*60,
                                   selected_gamma_counts=dict(selected), fallback_count=fallback,
                                   perturbation=check, synthetic=tests,
                                   seconds=perf_counter()-started, peak_MiB=memory()))
    print("completed", done, flush=True)


if __name__ == "__main__":
    run(sys.argv[1:] == ["--calibrate"])
