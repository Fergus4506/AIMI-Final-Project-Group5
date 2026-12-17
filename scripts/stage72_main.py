"""Stage 7.2 offline entry. Only the gated score action may read validation once."""
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import sys
from datetime import datetime, timezone
from time import perf_counter

ROOT = Path.cwd()
BASE = Path("artifacts/aptos_lp")
PARENT = BASE / "stage7_2"
RUN = PARENT / "run01"
OUT = Path("reports/aptos_linear_probe/stage7_2/run01")
LABEL = (BASE / "stage1_venv/validation.csv").resolve()
allow_label = False


def guard(event, args):
    global allow_label
    if event == "open" and isinstance(args[0], (str, bytes)):
        name = os.fsdecode(args[0]).replace("\\", "/").lower()
        parts = set(name.split("/"))
        if parts & {"test", "test.csv", "idrid", "test_images", "idrid.csv"}:
            raise PermissionError("Test material excluded")
        if "validation.csv" in parts:
            if not allow_label or Path(name).resolve() != LABEL or args[1] != "r":
                raise PermissionError("Validation closed")
            allow_label = False
    if event in ("socket.connect", "socket.getaddrinfo", "socket.bind", "socket.sendto"):
        raise PermissionError("Offline only")


assert __debug__ and sys.flags.isolated and Path(sys.prefix).resolve() == ROOT / ".venv"
assert Path(os.environ["TMP"]).resolve().is_relative_to(ROOT / PARENT)
sys.addaudithook(guard)
sys.path.insert(0, str(ROOT / "scripts"))
import numpy as np
import stage71_verify as old

SEEDS = old.SEEDS
MODELS = ("M4", "M6", "M7", "M8")
VALID = BASE / "stage6_4/run01/tokens/valid_ids.npy"
QA = old.AUDIT
now = lambda: datetime.now(timezone.utc).isoformat()


def save(path, obj):
    with path.open("x", encoding="utf8") as f:
        json.dump(obj, f, ensure_ascii=False, allow_nan=False, indent=2)


def check_history():
    g0 = old.load(QA / "g0.json")
    old.verify(g0["documents"])
    assert all(g0[k] == v for k, v in old.integrity().items())
    return g0["anchors"]


def prepare():
    begin = perf_counter()
    assert not (RUN / "blind").exists() and not list(PARENT.rglob("unseal.json"))
    print("Checking locked inputs", flush=True)
    anchors = check_history()
    _, evidence = old.exploratory()
    assert json.loads(json.dumps(evidence)) == old.load(QA / "g4.json")
    ids = np.load(VALID, allow_pickle=False)
    assert ids.shape == (421,)
    folder = RUN / "blind"
    folder.mkdir()
    np.save(folder / "order.npy", ids, allow_pickle=False)
    errors = {}
    with np.load(old.RUN / "heads.npz", allow_pickle=False) as heads:
        old.check_ids(heads["ids"], ids)
        for seed in SEEDS:
            path = old.RUN / f"fit/A0/40/{seed}/D-Count"
            with np.load(path / "scores.npz", allow_pickle=False) as z:
                old.check_ids(z["ids"], ids)
                raw = z["raw"].astype(float)
            old.probabilities(raw, (421, 5, 5))
            weight = np.asarray(old.load(path / "params.json")["w"])
            values = [heads[f"40_{seed}_{method}"] for method in ("T2", "T5", "RawT5")]
            values.append(old.fusion(raw))
            for model, value in zip(MODELS, values):
                old.probabilities(value, (421, 5))
                if model in ("M7", "M8"):
                    reference = (old.fusion(raw, weight) if model == "M7" else
                                 old.normalized(sum(raw[:, i, :] / 5 for i in range(5))))
                else:
                    reference = heads[f"40_{seed}_{'T2' if model == 'M4' else 'T5'}"]
                diff = float(np.max(np.abs(reference - value)))
                mismatch = int(np.sum(reference.argmax(1) != value.argmax(1)))
                assert diff <= 1e-6 and not mismatch
                key = f"{model}_{seed}"
                errors[key] = [diff, mismatch]
                np.save(folder / (key + ".npy"), value, allow_pickle=False)
    import torch
    report = dict(utc=now(), seconds=perf_counter()-begin, anchors=anchors,
                  errors=errors, numpy=np.__file__, torch=torch.__file__, python=sys.executable)
    save(RUN / "prepared.json", report)
    print(report)


from stage72_stats import evaluate, gate, effects, NAMES, COUNTS, history_checks
from tempfile import TemporaryDirectory


def predictions():
    folder = RUN / "blind"
    ids = np.load(folder / "order.npy", allow_pickle=False)
    old.check_ids(ids, np.load(VALID, allow_pickle=False))
    assert len(ids) == 421
    results = []
    for m in MODELS:
        row = []
        for s in SEEDS:
            p = np.load(folder / f"{m}_{s}.npy", allow_pickle=False)
            old.probabilities(p, (421, 5))
            row.append(p.argmax(1))
        results.append(row)
    return ids, np.array(results, dtype=np.int64)


def record_once(folder, metadata):
    assert not list(folder.rglob("unseal.json")), "Prior read attempt"
    save(folder / "run01/unseal.json", metadata)


def files():
    with (RUN / "env/docs.csv").open(encoding="utf-8-sig") as stream:
        docs = {Path(r["Path"]).relative_to(ROOT): r["Hash"].lower() for r in csv.DictReader(stream)}
    assert len(docs) == 3
    old.verify(docs)
    paths = [*docs, *Path("scripts").glob("*.py"), Path("scripts/stage72_run.ps1"),
             *[p for p in (RUN/"env").iterdir() if p.is_file()], *(RUN/"blind").glob("*.npy"),
             RUN/"prepared.json", QA/"g0.json", QA/"g4.json", old.RUN/"heads.npz", VALID,
             old.RUN/"sealed.json", old.RUN/"stage8.json", old.RUN/"unseal.json",
             LABEL.parent/"audit.json", old.REPORT/"decisions_quality.csv",
             old.OUT/"val_paired_summary.csv"]
    for s in SEEDS:
        for arm in ("A0","A1"):
            path = old.RUN / f"fit/{arm}/40/{s}/D-Count"
            paths.extend([path/"params.json", path/("scores.npz" if arm=="A0" else "deploy.json")])
    return {p.as_posix():old.digest(p) for p in sorted(paths)}


def export(tables, folder):
    folder.mkdir()
    for name, rows in tables.items():
        with (folder/f"{name}.csv").open("x", newline="", encoding="utf8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)


def dryrun():
    start = perf_counter()
    old.synthetic()
    ids, pred = predictions()
    assert not list(PARENT.rglob("unseal.json"))
    a = np.array([1., 3., 6., 4.])
    assert effects(a)[-1] == 0
    a[0] += 1
    assert effects(a)[-1] == -effects(a[[3,2,1,0]])[-1]
    assert gate([6,6,0], .1, -.01) == (True,False)
    assert gate([7,6,0], .1, -.01) == (True,True)
    assert gate([7,6,0], 0, 0) == (False,False)
    assert np.array([.5,.5,0,0,0]).argmax() == 0
    with TemporaryDirectory(dir=RUN/"runtime") as tmp:
        t = Path(tmp)
        (t/"run01").mkdir()
        record_once(t, {})
        for call in (lambda: record_once(t,{}), lambda: old.check_ids(ids[::-1],ids),
                     lambda: old.check_ids([1,1],[1,1]), lambda: old.probabilities(np.zeros((421,5)),(421,5)),
                     lambda: old.probabilities(np.full((421,5),np.nan),(421,5)),
                     lambda: old.probabilities(np.zeros((5,421)),(421,5)),
                     lambda: old.verify({RUN/"prepared.json":"tampered"}),
                     lambda: evaluate(np.zeros(421),pred[:,:2],False)):
            with np.testing.assert_raises((ValueError, AssertionError, FileExistsError)):
                call()
        y = np.random.default_rng(72).permutation(np.repeat(np.arange(5),COUNTS))
        tables = evaluate(y,pred,False)
        export(tables,t/"synthetic")
        # Confirm the archived fields and reference comparisons are available
        # before spending the one allowed label read.
        with (old.REPORT/"decisions_quality.csv").open(encoding="utf-8-sig") as f:
            prior = {(r["model"], int(r["seed"])):r for r in csv.DictReader(f)}
        for group in ("metrics","confusion"):
            for row in tables[group]:
                if row["model"] != "M8":
                    ref = prior[row["model"],row["seed"]]
                    for k in row.keys() - {"model","seed"}:
                        row[k] = type(row[k])(ref[k])
        with (old.OUT/"val_paired_summary.csv").open(encoding="utf-8-sig") as f:
            pairs = {(r["right"], r["metric"]):r for r in csv.DictReader(f)
                     if r["left"]=="T5" and r["budget"]=="40"}
        for row in tables["contrasts"]:
            if row["contrast"] in ("FA1","B5"):
                ref = pairs["T2" if row["contrast"]=="FA1" else "RawT5",row["metric"]]
                for k in ("mean","sample_sd","min","max","ci_low","ci_high"):
                    row[k+"_pp"] = float(ref[k])*100
        history_checks(tables)
        same = evaluate(y,np.zeros_like(pred),False)
        assert all(x["mean_pp"] == x["ci_low_pp"] == x["ci_high_pp"] == 0 for x in same["contrasts"])
        assert not any(g["quality"] for g in same["gates"])
    print("Synthetic checks passed", perf_counter()-start, flush=True)


def seal():
    check_history()
    _, evidence = old.exploratory()
    assert json.loads(json.dumps(evidence)) == old.load(QA / "g4.json")
    dryrun()
    manifest = dict(created=now(), files=files(), seeds=SEEDS, models=MODELS, epochs=old.EPOCHS,
                    contrasts=NAMES, draws=2000, rng=7007, classes=[0,1,2,3,4],
                    scope="M8 new; M4 M6 M7 paired reproduction; no test access")
    save(RUN/"seal.json", manifest)
    print("Seal SHA256", old.digest(RUN/"seal.json"))


def score():
    global allow_label
    t0 = perf_counter()
    sealed = RUN/"seal.json"
    auth = old.load(RUN/"approval.json")
    assert auth["digest"] == old.digest(sealed) and auth["reviewer"] == "audit72"
    assert auth["permission"] == "approved_once" and auth["review"] == "pass"
    assert not OUT.exists() and not list(PARENT.rglob("unseal.json"))
    check_history()
    manifest = old.load(sealed)
    assert files() == manifest["files"]
    ids, pred = predictions()
    expected = old.load(LABEL.parent/"audit.json")["manifests"][LABEL.name]["sha256"]
    OUT.parent.mkdir(exist_ok=True)
    tmp = OUT.parent/"pending"
    assert not tmp.exists()
    record_once(PARENT, dict(utc=now(), operator="Codex", approval=auth, scope=manifest["scope"]))
    start = perf_counter()
    allow_label = True
    raw = LABEL.read_bytes()
    assert not allow_label and hashlib.sha256(raw).hexdigest() == expected
    data = list(csv.DictReader(io.StringIO(raw.decode("utf-8-sig"))))
    old.check_ids(ids,[row["image_id"] for row in data])
    y = np.array([int(row["grade"]) for row in data],dtype=np.int64)
    tables = evaluate(y,pred,True)
    export(tables,tmp)
    save(tmp/"qa.json",dict(seal=auth["digest"],counts=COUNTS.tolist(), checks="passed",
         bootstrap=2000, rng=7007, rows={k:len(v) for k,v in tables.items()},
         sha256={p.name:old.digest(p) for p in sorted(tmp.glob("*.csv"))}))
    tmp.rename(OUT)
    save(RUN/"success.json",dict(utc=now(),seconds=perf_counter()-start,total=perf_counter()-t0))
    print("Paired validation and independent verification passed.")


if __name__ == "__main__":
    if sys.argv[1:] == ["prepare"]:
        prepare()
    elif sys.argv[1:] == ["dryrun"]:
        dryrun()
    elif sys.argv[1:] == ["seal"]:
        seal()
    elif sys.argv[1:] == ["score"]:
        score()
    elif sys.argv[1:] == ["recheck"]:
        check_history()
        assert files() == old.load(RUN/"seal.json")["files"]
        print("History and Stage 7.2 seal unchanged")
    elif sys.argv[1:] == ["plot"]:
        import stage72_plot
    else:
        raise ValueError("Unknown operation")
