"""Training-only and blind matrix audit. Does not access validation truth."""
import csv
import sys
from fractions import Fraction
from pathlib import Path
import numpy as np
import torch
from stage65_setup import environment, read, digest, save_once, verify, old, cd, EPOCHS
from stage64_review import table
from stage65_replay import inspect
from stage7_data import manifest, group, stratified
from stage7_eval import SEEDS, BUDGETS
from stage66_verify import verify as independent
import stage66_fusion as fusion

RUN=old.BASE/"stage7/run01"
OUT=old.OUT.parents[1]/"stage7/run01"
SRC=old.BASE/"stage6_6/run01"
HEAD="D-Count"
DOC=old.DOCS
HIST=(10,40)


def hash_files(files):
    return {str(p):digest(p) for p in sorted(set(files))}


def probability(p):
    assert np.all(np.isfinite(p)) and (p>=0).all() and p.shape[-1]==5
    np.testing.assert_allclose(p.sum(axis=-1),1.,rtol=0,atol=1e-6)


def check_split(arm,b,s,train,counts,searches):
    y,f,rows=group(train,b,s)
    record=dict(branch=arm,budget=b,seed=s,n=len(y),
                **{f"n{i}":int(np.sum(y==i)) for i in range(5)})
    if arm=="A1" and b in HIST:
        path=SRC/"folds"/str(b)/str(s)/HEAD/"train.npz"
        with np.load(path) as z:
            for k,a in (("rows",rows),("y",y),("folds",f)):
                np.testing.assert_array_equal(z[k],a)
        counts.append(dict(**record,source="6.6"))
        return y,f,rows,None
    root=RUN/"data"/arm/str(b)/str(s)
    rc=read(root/"receipt.json")
    assert digest(root/"train.npz")==rc["train_sha256"]
    assert rc["source_sha256"] in {digest(p) for p in [Path("scripts/stage7_data.py"),
            *list((RUN/"env").glob("stage7_data*.py"))]}
    with np.load(root/"train.npz") as z:
        for k,a in (("rows",rows),("y",y),("folds",f)):
            np.testing.assert_array_equal(z[k],a)
        gamma=z["gamma"]
    np.testing.assert_array_equal(np.sort(np.concatenate([np.flatnonzero(f==k) for k in range(5)])),
                                  np.arange(len(y)))
    for k,choice in enumerate(rc["choices"]):
        idx=f!=k
        assert choice["fold"]==k
        inner=np.asarray(choice["inner"])
        np.testing.assert_array_equal(inner,f if k==5 else stratified(y[idx],s+k,3))
        alt=y.copy()
        alt[~idx]=(alt[~idx]+1)%5
        np.testing.assert_array_equal(alt[idx],y[idx])
        mins=[int(np.bincount(y[idx][inner!=j],minlength=5).min()) for j in np.unique(inner)]
        assert min(mins)>0 and len(mins)==(5 if k==5 else 3)
        candidates=choice["candidates"]
        eligible=[x for x in candidates if min(x["hits_by_grade"])>0]
        assert len(candidates)==20 and bool(choice["safe_fallback"])==(not eligible)
        best=max(eligible or candidates,key=lambda x:(x["hits"],Fraction(*x["exact_macro_f1"]),
                                                       -x["gamma"],-x["C"]))
        assert choice["selected"]==[best["gamma"],best["C"]] and gamma[k]==best["gamma"]
        retries=choice.get("solver_retries",[])
        assert all(a["converged"]["gradient_inf"]<=1e-6 for a in retries)
        searches.append(dict(branch=arm,budget=b,seed=s,fold=k,inner_count=len(mins),
                             min_train_per_grade=min(mins),fallback=not eligible,
                             retries=len(retries),gamma=gamma[k],C=best["C"]))
    counts.append(dict(**record,source="stage7"))
    return y,f,rows,gamma


def inputs():
    train=manifest("train.csv")
    assert len({r["pixel_sha256"] for r in train})==len(train)==2383
    ids=np.load(old.RUN/"tokens/valid_ids.npy")
    assert len(set(ids))==421 and not set(ids).intersection(r["image_id"] for r in train)
    lp=RUN/"lp"
    receipt=read(lp/"integrity.json")
    verify(receipt["source_sha256"])
    verify({str(lp/p):sha for p,sha in receipt["files_sha256"].items()})
    assert len(receipt["files_sha256"])==78
    results={}
    counts,searches=[],[]
    for s in SEEDS:
        last=set()
        for b in BUDGETS:
            for arm in (("A1","A0") if b in HIST else ("A1",)):
                result=check_split(arm,b,s,train,counts,searches)
                results[arm,b,s]=result
            rows=set(results["A1",b,s][2])
            assert last<rows
            last=rows
    assert len(searches)==90 and len(counts)==21
    table(OUT/"training_counts.csv",counts)
    table(OUT/"gamma.csv",searches)
    return ids,results


def check_head(folder,ids,head,group,seed,legacy):
    y,f,rows,gamma=group
    if legacy:
        meta=read(folder/"deploy.json")
        assert meta["head"]==head
        assert all(digest(Path(p))==meta["files"][p] for p in meta["checkpoints"])
        assert digest(folder/"scores.npz")==meta["files"][str(folder/"scores.npz")]
    else:
        audit=read(folder/"audit.json")
        verify({str(folder/path):h for path,h in audit["outputs"].items()})
        assert len(audit["fits"])==(6 if head==HEAD else 1)
        assert all(max(t["reload_max_abs_diff"].values())<=1e-6 for t in audit["fits"])
    with np.load(folder/"scores.npz") as z:
        np.testing.assert_array_equal(z["ids"],ids)
        if head!=HEAD:
            p=z["T0"]
            probability(p)
            if not legacy:
                saved=torch.load(folder/"final/100.pth",map_location="cpu",weights_only=True)
                assert saved["metadata"]["train_sha256"]==cd.order_key(rows)
                assert saved["metadata"]["labels_sha256"]==cd.order_key(y)
                assert saved["metadata"]["gamma"]==gamma[-1]
                np.testing.assert_array_equal(saved["probs"].numpy(),p)
            return {head:p},None
        raw,pool=z["raw"].astype(float),z["pooled"].astype(float)
    assert raw.shape==(421,5,5) and pool.shape==(len(y),5,5)
    probability(raw)
    probability(pool)
    if not legacy:
        for k in range(6):
            tr=np.flatnonzero(f!=k)
            held=np.flatnonzero(f==k) if k<5 else None
            path=folder/(f"outer{k}" if k<5 else "final")
            alternate=y.copy()
            if k<5:
                alternate[held]=(alternate[held]+1)%5
            probs,_=inspect(path,alternate,tr,held,rows,gamma[k],seed+k if k<5 else seed,HEAD,.01)
            if k<5:
                np.testing.assert_allclose(pool[held],np.stack([probs[e] for e in EPOCHS],axis=1),
                                           atol=1e-6,rtol=0)
    params=fusion.estimate(pool,y,100)
    fused=fusion.apply(raw,params)
    independent(pool,y,100,raw,params,fused)
    return {m:fused[m] for m in ("T0","T2","T2c","T5")},params


def prepare():
    environment()
    assert not (RUN/"unseal.json").exists()
    ids,groups=inputs()
    values={}
    times=[]
    for (arm,b,s),group_data in groups.items():
        legacy=arm=="A1" and b in HIST
        for head in (("C-Match","D-Mean",HEAD) if arm=="A1" else (HEAD,)):
            folder=RUN/"fit"/arm/str(b)/str(s)/head
            pred,params=check_head(folder,ids,head,group_data,s,legacy)
            if params is not None:
                save_once(folder/"params.json",params)
            if legacy and head==HEAD:
                with np.load(SRC/"blind"/f"{b}_{s}_{HEAD}.npz") as z:
                    np.testing.assert_array_equal(z["ids"],ids)
                    for m,p in pred.items():
                        np.testing.assert_allclose(z[m],p,atol=1e-6,rtol=0)
                        np.testing.assert_array_equal(z[m].argmax(1),p.argmax(1))
            if arm=="A0":
                pred={"RawT5":pred["T5"]}
            for m,p in pred.items():
                probability(p)
                assert (b,s,m) not in values and p.shape==(421,5)
                values[b,s,m]=p
            ck=([Path(p) for p in read(folder/"deploy.json")["checkpoints"]] if legacy
                else sorted((folder/"final").glob("*.pth")))
            assert len(ck)==(5 if head==HEAD else 1)
            audit={} if legacy else read(folder/"audit.json")
            times.append(dict(branch=arm,budget=b,seed=s,head=head,reused=legacy,
                              seconds=audit.get("seconds","N/A"),peak_bytes=audit.get("peak_bytes","N/A"),
                              checkpoint_count=len(ck),stored_bytes=sum(x.stat().st_size for x in ck)))
    assert len(values)==96 and len(times)==51
    table(OUT/"compute.csv",times)
    path=RUN/"heads.npz"
    if path.exists():
        with np.load(path) as z:
            for (b,s,m),p in values.items():
                np.testing.assert_array_equal(z[f"{b}_{s}_{m}"],p)
    else:
        np.savez(path,ids=ids,**{f"{b}_{s}_{m}":p for (b,s,m),p in values.items()})
    print("96 head matrices and 104 LP candidates ready")


if __name__=="__main__":
    environment()
    if sys.argv[1]=="inputs":
        inputs()
    elif sys.argv[1]=="prepare":
        prepare()
    else:
        raise ValueError(sys.argv[1])
