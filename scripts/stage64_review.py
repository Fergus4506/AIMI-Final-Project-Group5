"""Training-only review, trigger for D, and single guarded validation pass."""
import csv
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import stage64_eval as report
from stage64_verify import verify_results
from stage64_sources import (environment, check, digest, verify, save_once, previous, BASE,
                             RUN, OUT, SRC, PRIOR, GROUPS, FEATURES)

read = previous.read


def metrics(y, p):
    check(p.shape == (len(y), 5), "incorrect shape")
    check(np.isfinite(p).all() and p.min() >= 0 and p.max() <= 1, "probability range")
    np.testing.assert_allclose(p.sum(1), 1., atol=1e-6, rtol=0.)
    rank = np.argsort(-p, axis=1, kind="stable")
    cm = np.zeros((5,5), int)
    np.add.at(cm, (y,rank[:,0]), 1)
    hits = cm.diagonal()
    support = cm.sum(1)
    check(support.min() > 0, "missing grade")
    flip = (rank[:,0] == 2) & (rank[:,1] == 3)
    return dict(correct=int(hits.sum()), total=len(y), accuracy=hits.sum()/len(y),
                macro_f1=float(np.mean(2*hits/(support+cm.sum(0)))),
                **{f"recall{k}":hits[k]/support[k] for k in range(5)},
                DR3_hits=int(hits[3]), DR3_second=int(((y==3)&(rank[:,1]==3)).sum()),
                DR3_n=int(support[3]), flip_rescue=int((flip & (y==3)).sum()),
                flip_harm=int((flip & (y==2)).sum()), flip_other=int((flip & (y!=2)&(y!=3)).sum()))


def check_a(path, y, folds):
    verify(read(path/"done.json"))
    log = read(path/"selection.json")["folds"]
    gamma = read(path/"gamma.json")
    check(len(log)==len(gamma)==6, "missing selections")
    info = []
    for k, entry in enumerate(log):
        keep = np.ones(len(y),bool) if k == 5 else folds != k
        candidates = entry["candidates"]
        check(len(candidates)==20 and {(w["gamma"], w["C"]) for w in candidates} ==
              {(g,c) for g in [0,.25,.5,.75,1] for c in [.01,.1,1,10]}, "incomplete grid")
        check(all(sum(w["hits_by_grade"]) == w["hits"] for w in candidates), "hits mismatch")
        feasible = [w for w in candidates if min(w["hits_by_grade"])>0]
        check(entry["safe_fallback"] == (not feasible), "incorrect fallback")
        for name, pair in entry["selected"].items():
            pool = feasible or candidates if name=="A-Safe" else candidates
            if name.startswith("A-g"):
                pool = [w for w in pool if w["gamma"] == int(name[3:])/100]
            pri, sec = ("macro_f1","hits") if name=="A-F1" else ("hits","macro_f1")
            chosen = sorted(pool, key=lambda w:(-w[pri],-w[sec],w["gamma"],w["C"]))[0]
            check(pair==[chosen["gamma"],chosen["C"]], f"selection {name}")
            if name=="A-Safe":
                check(pair[0]==gamma[k], "wrong gamma handed off")
        inner = np.array(entry["inner"])
        check(len(inner)==int(keep.sum()) and set(inner)==set(range(5 if k==5 else 3)), "inner size")
        if k==5:
            np.testing.assert_array_equal(inner,folds)
        info.append(dict(fold=k, gamma=gamma[k], C=entry["selected"]["A-Safe"][1],
                         fallback=int(not feasible), eligible=len(feasible), fits=len(entry["fits"])))
    return info


def table(path, rows):
    if path.exists():
        with path.open(encoding="utf-8-sig",newline="") as f:
            check(list(csv.DictReader(f)) == [{k:str(v) for k,v in r.items()} for r in rows], str(path))
    else:
        report.write_csv(path, rows)


def block(letter):
    names = getattr(report, letter)
    details, selected, checks, pred = [], [], [], {}
    ranks, solvers, paired = [], [], []
    for b,s in GROUPS:
        rel = Path(str(b))/str(s)
        path = RUN/letter/rel
        with np.load(SRC/rel/"base.npz") as z:
            y, ids, folds = z["y"], z["ids"], z["folds"]
        if letter=="A":
            selected.extend(dict(budget=b,seed=s,**row) for row in check_a(path,y,folds))
            for method,comp in read(path/"selection.json")["solver_comparison"].items():
                solvers.extend(dict(budget=b,seed=s,method=method,reference=comp["reference"],**row)
                               for row in comp["by_fold"])
        with np.load(path/"scores.npz") as z:
            for field, orig in [("ids", ids[len(y):]),("folds",folds),("y",y)]:
                np.testing.assert_array_equal(z[field], orig)
            pred[b,s] = {}
            for name in names:
                p = z[name]
                check(p.shape == (421,5) and p.min()>=0 and p.max()<=1 and np.isfinite(p).all(), name)
                np.testing.assert_allclose(p.sum(1), 1., atol=1e-6,rtol=0)
                pred[b,s][name] = p
                oof = z["oof_"+name]
                result = metrics(y,oof)
                details.append(dict(budget=b,seed=s,method=name,**result))
                by_grade, flip = report.rank_diagnostics(y, oof)
                check(flip["delta_hits"] == result["flip_rescue"]-result["flip_harm"], name)
                for row in by_grade:
                    check(row["rank1"] + row["rank2"] + row["rank3_to_5"] == row["support"], name)
                    ranks.append(dict(budget=b,seed=s,method=name,**row))
                if name in ("C0","D0-W"):
                    with np.load(PRIOR/rel/"scores.npz") as arch:
                        np.testing.assert_array_equal(oof.argmax(1),arch["oof"+name].argmax(1))
                        np.testing.assert_array_equal(p.argmax(1),arch[name].argmax(1))
            if letter=="D":
                candidate = z["oof_D-Count"].argmax(1)
                with np.load(RUN/"C"/rel/"scores.npz") as c:
                    for ref in report.D_MECHANISM:
                        base = (c if ref.startswith("C-") else z)["oof_"+ref].argmax(1)
                        paired.append(dict(budget=b,seed=s,reference=ref,
                                           disagreements=int((candidate!=base).sum()),
                                           saved=int(((candidate==y)&(base!=y)).sum()),
                                           harmed=int(((candidate!=y)&(base==y)).sum())))
            if letter=="C" and b==10:
                a = metrics(y,z["oof_C-Class"])
                c = metrics(y,z["oof_C-Match"])
                disagree = int((z["oof_C-Shared"].argmax(1) != z["oof_C-Class"].argmax(1)).sum())
                margin = 100*(a["correct"]-c["correct"]) >= -len(y)
                better = a["macro_f1"]>c["macro_f1"] or a["DR3_hits"]>c["DR3_hits"]
                checks.append(dict(seed=s, delta_hits=a["correct"]-c["correct"],
                                   delta_macro_f1_pp=100*(a["macro_f1"]-c["macro_f1"]),
                                   delta_DR3=a["DR3_hits"]-c["DR3_hits"], disagreements=disagree,
                                   qualifies=bool(margin and better)))
    table(OUT/("oof_"+letter+".csv"),details)
    table(OUT/("ranks_"+letter+".csv"),ranks)
    if selected:
        table(OUT/"selection_A.csv",selected)
        table(OUT/"solver_A.csv",solvers)
    if paired:
        table(OUT/"paired_oof_D.csv",paired)
    if checks:
        trigger = sum(t["qualifies"] for t in checks)>=2 and any(t["disagreements"] for t in checks)
        save_once(OUT/"trigger_D.json",dict(rows=checks,trigger=trigger))
        print("D trigger",trigger,checks)
    print(letter, len(details),"training OOF sets verified")
    return pred


def collect():
    scope = read(OUT/"scope.json")
    check(scope["run"] == RUN.name and scope["defer_B"] is True and
          scope["required"] == ["A", "C"] and scope["conditional"] == "D", "scope")
    check(digest(RUN/"B/calibration.json") == scope["B_calibration_sha256"], "B timing changed")
    for track in ("C","D"):
        if track == "C" or read(OUT/"trigger_D.json")["trigger"]:
            replay = read(RUN/f"replay_{track}.json")
            check(len(replay)==6*(1+6*len(getattr(report, track))), "missing replays")
            verify(replay)
    values = {k:{} for k in GROUPS}
    for letter in scope["required"]:
        for key, group in block(letter).items():
            values[key].update(group)
    if read(OUT/"trigger_D.json")["trigger"]:
        for key, group in block("D").items():
            values[key].update(group)
    check(sum(map(len,values.values())) == (126 if read(OUT/"trigger_D.json")["trigger"] else 96), "matrix")
    return values


def inventory():
    files = [p for p in RUN.rglob("*") if p.is_file() and p.suffix not in (".log", ".tmp")
             and p.name not in ("sealed.json","unseal.json")]
    files += list(Path("scripts").glob("stage64*.py"))
    files += [OUT/"trigger_D.json", OUT/"scope.json", Path("scripts/stage63_eval.py"),
              Path("scripts/stage62_audit.py")]
    return {str(p):digest(p) for p in files}


def main():
    environment()
    verify(read(RUN/"sources.json"))
    cmd, = sys.argv[1:]
    if cmd in ("A","B","C","D"):
        if cmd=="D":
            check(read(OUT/"trigger_D.json")["trigger"],"D not eligible")
        block(cmd)
        return
    check(cmd in ("seal","evaluate"), "bad mode")
    values = collect()
    if cmd=="seal":
        save_once(RUN/"sealed.json", inventory())
        return
    sealed = read(RUN/"sealed.json")
    check(sealed == inventory(), "unsealed changes")
    check(not (RUN/"unseal.json").exists(), "already unsealed")
    save_once(RUN/"unseal.json",dict(time=datetime.now(timezone.utc).isoformat(), seal=digest(RUN/"sealed.json")))
    v = BASE/"stage1_venv/validation.csv"
    data = v.read_bytes()
    check(hashlib.sha256(data).hexdigest()==read(v.parent/"audit.json")["manifests"][v.name]["sha256"], "validation")
    truth = list(csv.DictReader(io.StringIO(data.decode("utf-8-sig"))))
    ids = np.array([r["image_id"] for r in truth])
    y = np.array([int(r["grade"]) for r in truth])
    with np.load(FEATURES) as z:
        np.testing.assert_array_equal(ids,z["image_ids"][2383:])
    print(report.evaluate(y,ids,values,OUT))
    with (OUT/"seeds.csv").open(encoding="utf-8-sig") as f:
        rows = {(int(r["budget"]),int(r["seed"]),r["method"]):r for r in csv.DictReader(f)}
    for (b,s), group in values.items():
        for name,p in group.items():
            row = rows[b,s,name]
            m = metrics(y,p)
            check(m["correct"]==int(row["hits"]), "incorrect count")
            np.testing.assert_allclose([m[k] for k in report.METRICS], [float(row[k]) for k in report.METRICS],
                                       atol=1e-6,rtol=0)
    counts = verify_results(OUT,y,values)
    verify(sealed)
    save_once(OUT/"integrity.json",dict(seal=digest(RUN/"sealed.json"),
              unsealed=read(RUN/"unseal.json")["time"],verified=sum(map(len,values.values())),**counts))


if __name__ == "__main__":
    main()
