"""Prepare Stage 7 training groups and replay the Stage 6.4 A-Safe selector."""
import argparse
import csv
import os
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from stage64_a import BASE, FEATURES, GRID, choose, fit, metrics, read, save, sha, stratified
from stage7_retry import fit_with_extended_limits

STAGE1 = BASE / "stage1_venv"
OUT = BASE / "stage7/run01/data"
SEEDS = (17, 42, 2026)
SIZES = {5: 119, 10: 238, 20: 476, 40: 953, 100: 2383}
FEATURE_SOURCES = {
    "A0": (BASE / "pilot_import/stage4/aptos_reference.npz",
           "09b01ff30627d4723d8848fa7e16bf8e2198209147b00c98df0d82e889af242c"),
    "A1": (FEATURES, "2296d609116fdd9f4a42d36ac2c8039789f684b820d1a4bc535ddedaba948e49"),
}


def manifest(name):
    path = STAGE1 / name
    meta = read(STAGE1 / "audit.json")["manifests"][name]
    assert sha(path) == meta["sha256"]
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def inputs(arm):
    train = manifest("train.csv")
    ids = [r["image_id"] for r in train]
    assert len(set(ids)) == len({r["pixel_sha256"] for r in train}) == 2383
    source, digest = FEATURE_SOURCES[arm]
    assert sha(source) == digest
    with np.load(source, allow_pickle=False) as archive:
        columns = archive["image_ids"]
        if arm == "A1":
            assert columns[:2383].tolist() == ids
        positions = {key: i for i, key in enumerate(columns)}
        assert len(positions) == len(columns)
        features = archive["features"][[positions[key] for key in ids]]
    assert features.shape == (2383, 384) and np.isfinite(features).all()
    return train, features


def group(train, budget, seed):
    subset = train if budget == 100 else manifest(f"seed{seed}_{budget:02d}pct.csv")
    pos = {r["image_id"]: i for i, r in enumerate(train)}
    rows = np.array([pos[r["image_id"]] for r in subset], dtype=np.int64)
    assert len(set(rows)) == len(rows) == SIZES[budget]
    assert [train[i] for i in rows] == subset
    y = np.array([int(r["grade"]) for r in subset], dtype=np.int64)
    assert np.isin(y, np.arange(5)).all()
    return y, stratified(y, seed, 5), rows


def search(x, y, inner):
    results = {}
    retries = []
    for k in np.unique(inner):
        assert np.bincount(y[inner != k], minlength=5).min() > 0, (k, y.tolist())
    for key in GRID:
        merged = np.full((len(y), 5), np.nan)
        for k in np.unique(inner):
            held = inner == k
            args = (x[~held], y[~held], x[held], *key)
            try:
                merged[held], _, _ = fit(*args)
            except RuntimeError as error:
                if not error.args or not isinstance(error.args[0], tuple):
                    raise
                n, gamma, c, failed = error.args[0]
                if not (np.isfinite(failed["loss"]) and
                        (failed["iterations"] >= 300 or failed["evaluations"] >= 498)):
                    raise
                print("A-Safe retry", int(k), n, gamma, c, failed, flush=True)
                merged[held], _, recovered = fit_with_extended_limits(*args)
                retries.append(dict(inner_fold=int(k), n=n, gamma=gamma, C=c,
                                    failed=failed, converged=recovered))
        assert np.isfinite(merged).all()
        results[key] = metrics(y, merged)
    choices, fallback = choose(results)
    return dict(selected=choices["A-Safe"], safe_fallback=fallback, solver_retries=retries,
                candidates=[dict(gamma=g, C=c, hits=hits,
                                 exact_macro_f1=[f1.numerator, f1.denominator],
                                 hits_by_grade=tp)
                            for (g, c), (hits, f1, tp) in results.items()])


def prepare(arm, budget, seed, train, features):
    start = perf_counter()
    dest = OUT / arm / str(budget) / str(seed)
    dest.mkdir(parents=True, exist_ok=True)
    target = dest / "train.npz"
    receipt = dest / "receipt.json"
    if receipt.exists():
        assert sha(target) == read(receipt)["train_sha256"]
        return
    y, folds, rows = group(train, budget, seed)
    x = features[rows]
    choices = []
    for k in range(6):
        tr = folds != k
        inner = folds if k == 5 else stratified(y[tr], seed + k, 3)
        record = search(x[tr], y[tr], inner)
        choices.append(dict(fold=k, inner=inner.tolist(), **record))
    gamma = np.asarray([c["selected"][0] for c in choices])
    tmp = dest / "train.tmp.npz"
    ids = np.asarray([train[i]["image_id"] for i in rows])
    np.savez(tmp, y=y, folds=folds, rows=rows, gamma=gamma, ids=ids)
    tmp.replace(target)
    save(receipt, dict(train_sha256=sha(target), feature_sha256=FEATURE_SOURCES[arm][1],
                       source_sha256=sha(Path(__file__)),
                       retry_source_sha256=sha(Path(__file__).with_name("stage7_retry.py")),
                       seconds=perf_counter()-start,
                       counts=np.bincount(y).tolist(), choices=choices))
    print(arm, budget, seed, gamma.tolist(), sha(target), perf_counter()-start, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=("A0", "A1"))
    parser.add_argument("--budget", type=int)
    parser.add_argument("--seed", type=int, choices=SEEDS)
    args = parser.parse_args()
    assert __debug__ and Path(sys.prefix).resolve() == Path(".venv").resolve()
    assert Path.cwd() == Path(__file__).resolve().parents[1]
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "-1"
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    for arm in ((args.arm,) if args.arm else ("A1", "A0")):
        train, features = inputs(arm)
        for budget in ((args.budget,) if args.budget else
                       ((5, 20, 100) if arm == "A1" else (10, 40))):
            for seed in ((args.seed,) if args.seed else SEEDS):
                prepare(arm, budget, seed, train, features)


if __name__ == "__main__":
    main()
