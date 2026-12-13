"""Stage 6.2: read sealed training OOF probabilities only. No fitting."""
import csv
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

BASE = Path("artifacts/aptos_lp")
SRC = BASE / "stage6_1/run01"
OUT = Path("reports/aptos_linear_probe/stage6_2/run01")


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def read(p):
    return json.loads(p.read_text(encoding="utf-8"))


def audit(b, seed, locks):
    n = {10: 238, 40: 953}[b]
    folder = SRC / str(b) / str(seed)
    file = folder / "base.npz"
    hashes = folder / "fold_hashes.json"
    for p in (file, hashes):
        assert sha(p) == locks[0][str(p)]
    assert sha(file) == locks[1][str(file)]
    manifest = BASE / "stage1_venv" / f"seed{seed}_{b}pct.csv"
    assert sha(manifest) == read(manifest.parent / "audit.json")["manifests"][manifest.name]["sha256"]
    with manifest.open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    with np.load(file, allow_pickle=False) as z:
        ids, y, folds = z["ids"][:n], z["y"], z["folds"]
        c, l, g = [z[k].astype(float) for k in ("C0", "C2", "C2-G")]
    assert len(set(ids)) == n and ids.tolist() == [r["image_id"] for r in rows]
    assert y.tolist() == [int(r["grade"]) for r in rows]
    rng = np.random.default_rng(seed)
    assert set(y) == set(range(5)) and set(folds) == set(range(5))
    for grade in range(5):
        ix = rng.permutation(np.flatnonzero(y == grade))
        assert len(ix) >= 5 and np.array_equal(folds[ix], np.arange(len(ix)) % 5)
    splits = read(hashes)
    assert len(splits) == 5
    for k, pair in enumerate(splits):
        for name, mask in (("train", folds != k), ("held", folds == k)):
            assert hashlib.sha256(ids[mask].tobytes()).hexdigest() == pair[name]
    for p in (c, l, g):
        assert p.shape == (n, 5) and np.isfinite(p).all() and np.all((0 <= p) & (p <= 1))
        assert np.allclose(p.sum(1), 1, atol=1e-6, rtol=0)
    ok, local, glob = [p.argmax(1) == y for p in (c, l, g)]
    counts = [int(m.sum()) for m in (~ok & local & ~glob, ~ok & ~local & glob,
                                     ~ok & local & glob, ok & ~local & glob, ok & local & ~glob)]
    result = []
    for name, p in (("C0", c), ("C3", (c+l)/2), ("C3-G", (c+g)/2)):
        h = p.argmax(1)
        matrix = np.bincount(5*y+h, minlength=25).reshape(5, 5)
        tp = matrix.diagonal()
        totals = matrix.sum(1)
        result.append(dict(budget=b, seed=seed, model=name, n=n, correct=int(tp.sum()),
                           acc=float(tp.sum()/n), macro_f1=float(np.mean(2*tp/(totals+matrix.sum(0)))),
                           recall=(tp/totals).tolist(), dr23=int(matrix[2, 3]), dr32=int(matrix[3, 2]),
                           rescue=int((~ok & (h == y)).sum()), harm=int((ok & (h != y)).sum())))
    return dict(base_sha256=sha(file), complements=counts, support=totals.tolist(), metrics=result)


def weights(d, counts):
    if (counts <= 0).any():
        raise ValueError("missing grade")
    n = 2 / (1/counts[:-1] + 1/counts[1:])
    r = n / (n+20)
    low = d.min(1)
    return r, np.clip(.5 + 2*(r*low + (1-r)*low.mean()), 0, 1)


def restore(q):
    blocks = []
    for v in q:
        blocks.append([float(v), 1])
        while len(blocks) > 1 and blocks[-2][0] < blocks[-1][0]:
            b, j = blocks.pop()
            a, i = blocks.pop()
            blocks.append([(a*i+b*j)/(i+j), i+j])
    projected = np.repeat(*zip(*blocks))
    return -np.diff(np.r_[1., projected, 0.])


def synthetic():
    counts = np.full(5, 10)
    d = np.array([[-.03, .04], [.01, .02], [.01, .01], [.01, .01]])
    r, a = weights(d, counts)
    assert np.allclose(r, 1/3) and np.isclose(a[0], .48) and np.all(a[1:] > .5)
    rare = counts.copy()
    rare[0] = 1
    assert weights(d, rare)[0][0] < r[0]
    for v in (-1, 0, 1):
        assert np.all(weights(np.full_like(d, v), counts)[1] == .5 + v*.5)
    try:
        weights(d, counts*0)
    except ValueError:
        pass
    else:
        raise AssertionError("missing grade accepted")
    q = np.array([.6, .2, .9, .1])
    p = restore((1-a)*q + a*q)
    assert np.allclose(p, [.4, .05, 0, .45, .1])
    assert (p >= 0).all() and np.isclose(p.sum(), 1)
    assert np.allclose(restore([0, .2, .6, .8]), [.6, 0, 0, 0, .4])
    assert restore([.5, 0, 0, 0]).argmax() == 0


def compare(groups):
    independent = read(OUT/"independent.json")["runs"]
    assert len(groups) == len(independent) == 6
    for group, other in zip(groups, independent):
        assert group["complements"] == other["branch_counts"]
        assert group["support"] == other["class_counts"]
        for m in group["metrics"]:
            assert (m["budget"], m["seed"], m["n"]) == (other["label_fraction"], other["seed"], other["n"])
            a = other["metrics"][m["model"]]
            assert sum(a["correct_counts"]) == m["correct"]
            assert [m["dr23"], m["dr32"]] == [a["confusion"][2][3], a["confusion"][3][2]]
            assert m["rescue"] == a.get("rescues_vs_C0", 0) and m["harm"] == a.get("errors_vs_C0", 0)
            np.testing.assert_allclose([m["acc"], m["macro_f1"], *m["recall"]],
                                       [a["accuracy"], a["macro_f1"], *a["recalls"]], atol=1e-6, rtol=0)
    for b in (10, 40):
        rows = [g["metrics"] for g in groups if g["metrics"][0]["budget"] == b]
        wins = [l["seed"] for _, l, g in rows if l["acc"] > g["acc"] and l["macro_f1"] > g["macro_f1"]]
        print("Budget, qualifying seeds:", b, wins)
        for models in zip(*rows):
            print(models[0]["model"], np.mean([[m["acc"], m["macro_f1"], m["recall"][3]] for m in models], axis=0))


def main():
    start = time.perf_counter()
    if not __debug__ or Path(sys.prefix).resolve() != Path(".venv").resolve():
        raise RuntimeError("Require repo .venv with assertions enabled")
    assert all(os.environ[k] == "1" for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"))
    locked, sealed = SRC/"locked.json", SRC/"sealed.json"
    locks = read(locked), read(sealed)
    assert locks[1][str(locked)] == sha(locked)
    assert sha(Path("models/stage6/run01/A1/student.pth")) == "b7aac200a503d03eaa802f82e6b673bd91f74a96d91b2afed9b8f1322f8ec314"
    assert sha(BASE/"stage6/run01/A1/features.npz") == "2296d609116fdd9f4a42d36ac2c8039789f684b820d1a4bc535ddedaba948e49"
    synthetic()
    groups = [audit(b, s, locks) for b in (10, 40) for s in (17, 42, 2026)]
    compare(groups)
    output = dict(locked=sha(locked), sealed=sha(sealed), groups=groups)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT/"audit.json").write_text(json.dumps(output, indent=2)+"\n", encoding="utf-8")
    for group in groups:
        for m in group["metrics"]:
            print(*(m[k] for k in ("budget", "seed", "model", "correct", "acc", "macro_f1", "rescue", "harm")))
    print("Seconds", time.perf_counter()-start)


if __name__ == "__main__":
    main()
