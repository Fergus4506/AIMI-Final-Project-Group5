"""Locked CPU experiment. No validation labels."""
from pathlib import Path
import ctypes
import sys
import time
import json
import os
import subprocess

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import torch
import stage62_audit as old
from stage62_audit import sha, read, BASE, SRC
from stage63_fit import fit, blend, project, group, choose, CS
from stage63_verify import verify, fusion_weights, verify_group

RUN = BASE/"stage6_3/run02"
OUT = Path("reports/aptos_linear_probe/stage6_3/run02")
GROUPS = [(b, s) for b in (10, 40) for s in (17, 42, 2026)]
FEATURES = BASE/"stage6/run01/A1/features.npz"


def save(file, value):
    with file.open("x", encoding="utf-8") as f:
        json.dump(value, f, indent=2, allow_nan=False)


def memory():
    counters = (ctypes.c_size_t*10)()
    counters[0] = ctypes.sizeof(counters)
    assert ctypes.windll.psapi.GetProcessMemoryInfo(ctypes.c_void_p(-1), ctypes.byref(counters), counters[0])
    return counters[1]/2**20


def checks():
    old.synthetic()
    y = np.repeat(np.arange(5), 10)
    rng = np.random.default_rng(63)
    s, i = rng.random((2, 50, 4))
    for a, b in [(s, i), (s, s)]:
        w, _ = blend(y, a, b)
        for key, v in fusion_weights(y, a, b).items():
            np.testing.assert_allclose(w[key], v, atol=1e-10)
    try:
        blend(y[10:], s[10:], i[10:])
    except ValueError:
        pass
    else:
        raise AssertionError("missing grade")
    np.testing.assert_allclose(project(np.array([[.6,.2,.9,.1]])), [[.4,.05,0,.45,.1]])
    assert choose(dict.fromkeys(CS, 1)) == .01
    x = rng.normal(size=(50, 8))
    for m in ("C0", "D0-W", "D1", "D2", "P"):
        def trial(labels):
            hits = {}
            for c in CS:
                q, _, _ = fit(x[:48], labels[:48], x[:48], c, m)
                hits[c] = int(((project(q) if q.shape[1] == 4 else q).argmax(1) == labels[:48]).sum())
            return choose(hits), fit(x[:48], labels[:48], x[48:], choose(hits), m)[0]
        changed = y.copy()
        changed[48:] = 0
        a, p = trial(y)
        b, q = trial(changed)
        assert a == b and np.array_equal(p, q)
    print("synthetic passed", flush=True)


def hashes(paths):
    return {str(p): sha(p) for p in paths}


def check_lock(path):
    for f, h in read(path).items():
        assert sha(Path(f)) == h, f


def preflight():
    assert 0 < memory() < 2048
    checks()
    locked, sealed = SRC/"locked.json", SRC/"sealed.json"
    ref = read(old.OUT/"audit.json")
    assert sha(locked) == ref["locked"] and sha(sealed) == ref["sealed"]
    locks = read(locked), read(sealed)
    student = Path("models/stage6/run01/A1/student.pth")
    assert sha(student) == "b7aac200a503d03eaa802f82e6b673bd91f74a96d91b2afed9b8f1322f8ec314"
    assert sha(FEATURES) == "2296d609116fdd9f4a42d36ac2c8039789f684b820d1a4bc535ddedaba948e49"
    files = [locked, sealed, student, FEATURES, *RUN.glob("env/*.txt"),
             *Path("docs/aptos_linear_probe").glob("3[0-3]*md")]
    files += [Path("scripts")/(s+".py") for s in ("stage61_fit", "stage62_audit", "stage63_fit",
              "stage63_run", "stage63_verify", "run_aptos_lp_stage2")]
    for j, (b, s) in enumerate(GROUPS):
        assert old.audit(b, s, locks) == ref["groups"][j]
        folder = SRC/str(b)/str(s)
        assert sha(folder/"pred.npz") == locks[1][str(folder/"pred.npz")]
        files += [folder/"base.npz", folder/"pred.npz", BASE/"stage1_venv"/f"seed{s}_{b}pct.csv"]
    save(RUN/"config.json", dict(head=subprocess.check_output(["git","rev-parse","HEAD"]).decode().strip(),
                                 groups=GROUPS, grid=CS, python=sys.version, torch=torch.__version__,
                                 numpy=np.__version__, threads=torch.get_num_threads(), synthetic="pass"))
    save(RUN/"locked.json", hashes([*files, RUN/"config.json"]))
    print("G0 G1 OK")


def one(b, s):
    start = time.perf_counter()
    rel = Path(str(b))/str(s)
    path = RUN/rel
    path.mkdir(parents=True)
    with np.load(SRC/rel/"base.npz") as z:
        ids, y, folds, c0 = [z[k] for k in ("ids","y","folds","C0")]
    with np.load(FEATURES) as z:
        all_ids, x = z["image_ids"], z["features"]
    assert len(set(all_ids)) == 2804 and x.shape == (2804,384) and np.isfinite(x).all()
    assert np.array_equal(ids[len(y):], all_ids[2383:])
    index = {key:i for i,key in enumerate(all_ids[:2383])}
    tr = [index[k] for k in ids[:len(y)]]
    print("group", b, s, flush=True)
    group(x[tr], y, folds, s, x[2383:], all_ids[2383:], path)
    with np.load(path/"scores.npz") as scores, np.load(SRC/rel/"pred.npz") as pred:
        verify_group(scores, rel, len(y), ids, y, folds, c0, pred["C0"])
    timing = dict(seconds=time.perf_counter()-start, peak_MiB=memory())
    save(path/"timing.json", timing)
    save(path/"done.json", hashes(path.glob("*")))
    print(timing, flush=True)
    assert timing["peak_MiB"] <= 2048


def main():
    if not __debug__ or Path(sys.prefix).resolve() != Path(".venv").resolve():
        raise RuntimeError("require repo .venv with assertions")
    assert Path.cwd() == Path(__file__).resolve().parents[1] and RUN.resolve().is_relative_to(Path.cwd())
    assert torch.get_num_threads() == 1 and not os.environ["CUDA_VISIBLE_DEVICES"]
    torch.set_num_interop_threads(1)
    cmd = sys.argv[1]
    if cmd == "check":
        preflight()
        return
    check_lock(RUN/"locked.json")
    if cmd == "first":
        one(10, 17)
        return
    first = read(RUN/"10/17/timing.json")
    assert first["seconds"]*3*(1+953/238) <= 5400 and first["peak_MiB"] <= 2048
    for b,s in GROUPS:
        done = RUN/str(b)/str(s)/"done.json"
        if not done.exists() and cmd == "rest":
            one(b,s)
        check_lock(done)
    if cmd == "seal":
        check_lock(RUN/"locked.json")
        info = verify(RUN)
        assert info["predictions_verified"] == 72
        save(RUN/"review.json", info)
        save(RUN/"sealed.json", hashes([*RUN.rglob("*.npz"), *RUN.rglob("*.json"),
                                        *Path("scripts").glob("stage63*.py")]))
        print(info)


if __name__ == "__main__":
    main()
