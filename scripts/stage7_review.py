"""Lock development outputs, allow one validation read, and pin Stage 8 references."""
import csv
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path
import sys
import tempfile
import numpy as np
from stage7_audit import (RUN,OUT,SRC,DOC,HEAD,HIST,SEEDS,BUDGETS,hash_files,
                          read,digest,save_once,old,environment,probability,table)
from stage7_eval import METHODS,COUNTS,evaluate,tests
from stage7_verify import verify_results
from stage7_plots import plots
from stage66_oof import checks

LOCK=RUN/"sealed.json"
USED=RUN/"unseal.json"
FULL=100,17,"A0"
CS=(.01,.1,1.,10.)


def inventory():
    from stage6_train import CK
    files=[p for p in RUN.rglob("*") if p.is_file() and p not in (LOCK,USED)
           and p.suffix not in (".log",".tmp") and p.name!="stage8.json"]
    files.extend([old.BASE/"stage1_venv/audit.json",old.RUN/"tokens/valid_ids.npy",CK,OUT/"inference.csv",Path("scripts/extract_stage4.py"),Path("scripts/run_aptos_lp_stage2.py")])
    files.extend(Path("scripts").glob("stage7*.*"))
    files.extend(p for p in Path("scripts").glob("stage6*.py"))
    files.extend(DOC.glob("5[678]*md"))
    files.extend(OUT/name for name in ("training_counts.csv","gamma.csv","compute.csv"))
    files.extend([Path("models/stage6/run01/A1/student.pth"),old.RUN/"tokens/audit.json"])
    for dep in (RUN/"fit").rglob("deploy.json"):
        files.extend(map(Path,read(dep)["checkpoints"]))
    return hash_files(files)


def validate(lock,current,used,ids,expected,count):
    if used or not lock or lock!=current or count!=122:
        raise ValueError("Invalid or previously used seal")
    if len(set(ids))!=421 or not np.array_equal(ids,expected):
        raise ValueError("Invalid validation identities")


def load():
    expected=np.load(old.RUN/"tokens/valid_ids.npy")
    with np.load(RUN/"heads.npz") as z:
        ids=z["ids"]
        values={}
        for key in set(z.files)-{"ids"}:
            b,s,m=key.split("_")
            values[int(b),int(s),m]=z[key]
    assert len(values)==96
    lp={}
    for b in BUDGETS:
        for s in SEEDS:
            for m in METHODS[2:]:
                p=values[b,s,m]
                assert p.shape==(421,5)
                probability(p)
            if b in HIST:
                probability(values[b,s,"RawT5"])
            if b==100 and s!=17:
                continue
            for arm in ("A0","A1"):
                folder=RUN/"lp"/arm/str(b)/str(s)
                with np.load(folder/"scores.npz") as z:
                    np.testing.assert_array_equal(z["ids"],ids)
                    np.testing.assert_array_equal(z["C"],CS)
                    p=z["probs"]
                    assert p.shape==(4,421,5)
                    probability(p)
                    lp[b,s,arm]=p
    validate({"ok":1},{"ok":1},False,ids,expected,len(lp)+len(values))
    return ids,values,lp


def choose(y,heads,lp):
    values=heads.copy()
    selected={}
    trials=[]
    for key,p in lp.items():
        hits=(p.argmax(2)==y).sum(1)
        idx=1 if key==FULL else int(hits.argmax())
        if key==FULL:
            assert idx==1 and hits[idx]==351
        assert CS[idx]==min(c for c,n in zip(CS,hits) if n==max(hits))
        values[key]=p[idx]
        selected[key]=idx
        b,s,m=key
        for j,(c,n) in enumerate(zip(CS,hits)):
            trials.append(dict(budget=b,seed=s,method=m,C=c,correct=int(n),selected=j==idx))
    return values,selected,trials


def history(values,y):
    for b,total in zip(BUDGETS,(959,986,1009,1030,351)):
        counts=[sum(p.argmax(1)==y) for (n,_,m),p in values.items() if n==b and m=="A0"]
        assert sum(counts)==total
    for b in HIST:
        for m,hits,dr in (("T5",1021,16),("T2c",1014,13)) if b==10 else (
                ("T5",1067,27),("T2c",1067,28)):
            preds=np.stack([values[b,s,m].argmax(1) for s in SEEDS])
            assert (preds==y).sum()==hits and (preds[:,y==3]==3).sum()==dr
    return True


def deployment(b,selected):
    files=[Path("models/stage6/run01/A1/student.pth")]
    members=[]
    for s in SEEDS:
        folder=RUN/"fit/A1"/str(b)/str(s)/HEAD
        ck=([Path(p) for p in read(folder/"deploy.json")["checkpoints"]] if b in HIST
            else [folder/"final"/f"{e}.pth" for e in (10,20,30,50,100)])
        assert len(ck)==5 and all(p.exists() for p in ck)
        files.extend(ck+[folder/"params.json"])
        members.append(dict(seed=s,models=list(map(str,ck)),params=str(folder/"params.json")))
    linear=[]
    for key in [(b,s,"A0") for s in SEEDS]+[FULL]:
        n,s,_=key
        folder=RUN/"lp/A0"/str(n)/str(s)
        files.extend([folder/"weights.npy",folder/"fit.json"])
        linear.append(dict(budget=n,seed=s,C=CS[selected[key]],index=selected[key],
                           path=str(folder/"weights.npy"),intercept="last row"))
    from stage6_train import CK
    files.append(CK)
    return dict(budget=b,primary="A1 D-Count T5",heads=members,linear=linear,
                original=str(CK),student=str(files[0]),classes=list(range(5)),
                epochs=[10,20,30,50,100],ties="smallest grade",
                inference="same image transforms as original feature recipes; recompute neither gamma nor fusion",
                transforms=dict(size=392,mean=[.5]*3,std=[.5]*3,A0="stage7_tokens.pilot_input",A1="stage64_tokens.image_input"),
                training_groups=[str(SRC/"folds"/str(b)/str(s)/HEAD/"train.npz" if b in HIST else RUN/"data/A1"/str(b)/str(s)/"train.npz") for s in SEEDS],
                seal=digest(LOCK) if LOCK.exists() else None,sha256=hash_files(files))


def synthetic():
    checks()
    tests()
    z=np.arange(421)
    for a,b,used,ids,n in [({}, {},False,z,122),({"a":1},{"a":2},False,z,122),
                (1,1,True,z,122),(1,1,False,z[::-1],122),(1,1,False,z*0,122),(1,1,False,z,121)]:
        with np.testing.assert_raises(ValueError):
            validate(a,b,used,ids,z,n)
    y=np.repeat(np.arange(5),COUNTS)
    rng=np.random.default_rng(55)
    values={(b,s,m):rng.dirichlet(np.ones(5),421)
            for b in BUDGETS for m in METHODS for s in SEEDS
            if not (b==100 and s!=17 and m in ("A0","A1"))}
    for b in HIST:
        for s in SEEDS:
            values[b,s,"RawT5"]=rng.dirichlet(np.ones(5),421)
    values[FULL]=np.eye(5)[y]
    values[FULL][216:286]=np.eye(5)[0]
    with tempfile.TemporaryDirectory(dir=RUN.parent) as tmp:
        d=evaluate(y,values,Path(tmp))
        print(verify_results(y,values,Path(tmp),d))
        plots(Path(tmp))
        json.dumps(d,allow_nan=False)
    print("Synthetic gates, evaluation, figures and independent verification passed")


def main(cmd):
    environment()
    if cmd=="test":
        synthetic()
        return
    assert not USED.exists() and not list(OUT.glob("val_*"))
    ids,heads,lp=load()
    if cmd=="seal":
        for b in (5,10,20,40):
            deployment(b,{k:1 for k in lp})
        save_once(LOCK,inventory())
        print("sealed",digest(LOCK))
        return
    assert cmd=="evaluate"
    current=inventory()
    validate(read(LOCK),current,USED.exists(),ids,np.load(old.RUN/"tokens/valid_ids.npy"),len(lp)+len(heads))
    stamp=datetime.now(timezone.utc).isoformat()
    with USED.open("x",encoding="utf-8") as f:
        json.dump(dict(utc=stamp,seal=digest(LOCK)),f)
    path=old.BASE/"stage1_venv/validation.csv"
    raw=path.read_bytes()
    assert hashlib.sha256(raw).hexdigest()==read(path.parent/"audit.json")["manifests"][path.name]["sha256"]
    data=list(csv.DictReader(io.StringIO(raw.decode("utf-8-sig"))))
    np.testing.assert_array_equal(ids,[r["image_id"] for r in data])
    y=np.array([int(r["grade"]) for r in data])
    values,selected,trials=choose(y,heads,lp)
    table(OUT/"val_lp.csv",trials)
    decision=evaluate(y,values,OUT)
    proof=verify_results(y,values,OUT,decision)
    assert history(values,y)
    assert current==inventory()
    save_once(RUN/"stage8.json",deployment(decision["stage8_budget"],selected))
    save_once(OUT/"val_selection.json",decision)
    plots(OUT)
    save_once(OUT/"integrity.json",dict(utc=stamp,seal=digest(LOCK),independent=proof,
        next_stage_config=digest(RUN/"stage8.json"),
        reports={p.name:digest(p) for p in OUT.glob("val_*")}))
    print("Verified",proof,decision["first_catch_up"],decision["stage8_budget"])


if __name__=="__main__":
    fresh=not USED.exists()
    try:
        main(sys.argv[1])
    except Exception as error:
        if fresh and USED.exists() and sys.argv[1]=="evaluate":
            save_once(RUN/"interruption.json",dict(seal=digest(LOCK),error=type(error).__name__,
                      utc=datetime.now(timezone.utc).isoformat(),completed=sorted(p.name for p in OUT.glob("val_*"))))
        raise
