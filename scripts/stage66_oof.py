"""Produce paired Stage 6.6 OOF evidence and decide whether validation is eligible."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import time
import csv
import numpy as np
from stage66_inputs import (RUN, OUT, KEYS, paths, read, save_once, digest,
                            verify, environment, EPOCHS, table)
import stage66_fusion as fusion
import stage66_metrics as metrics
from stage66_verify import verify as independent


def guard(seal, current, used, ids, expected, count):
    if used or not seal or seal!=current or count!=120:
        raise ValueError("Validation access blocked")
    if not np.array_equal(ids,expected) or len(set(ids))!=len(expected):
        raise ValueError("Incorrect ID sequence")


def checks():
    fusion._test()
    ids=np.arange(421)
    for seal,current,used,keys,n in [({}, {},False,ids,120),({1:2},{1:3},False,ids,120),
        ({1:2},{1:2},True,ids,120),({1:2},{1:2},False,ids[::-1],120),
        ({1:2},{1:2},False,ids*0,120),({1:2},{1:2},False,ids,119)]:
        with np.testing.assert_raises(ValueError):
            guard(seal,current,used,keys,ids,n)
    guard({1:2},{1:2},False,ids,ids,120)
    y=np.repeat(np.arange(5),[122,23,63,12,18])
    p=np.full((238,5,5),.2)
    a=fusion.estimate(p,y,10)
    assert abs(a["lambda"][3]-12/59.6)<1e-12
    independent(p,y,10,p,a,fusion.apply(p,a))
    print("Synthetic guards, isolation inputs and endpoints ready",flush=True)


def fold_params(p,y,idx,epoch):
    return fusion.estimate(p,y[idx],epoch)


def merge(key):
    b,s,h=key
    _,folder=paths(*key)
    with np.load(folder/"train.npz") as z:
        y,folds,raw=z["y"],z["folds"],z["pooled"].astype(float)
    assert len(y)=={10:238,40:953}[b]
    probs={m:np.full((len(y),5),np.nan) for m in fusion.METHODS}
    dest=RUN/"oof"/str(b)/str(s)/h
    dest.mkdir(parents=True,exist_ok=True)
    audits=[]
    for k in range(5):
        with np.load(folder/f"{k}.npz") as z:
            tr,held,inner,p,e=z["tr"],z["held"],z["inner"],z["outer"],int(z["epoch"])
        np.testing.assert_array_equal(tr,np.flatnonzero(folds!=k))
        np.testing.assert_array_equal(held,np.flatnonzero(folds==k))
        np.testing.assert_array_equal(raw[held],p)
        params=fold_params(inner,y,tr,e)
        alt=y.copy()
        alt[held]=(alt[held]+1)%5
        assert params==fold_params(inner,alt,tr,e)
        result=fusion.apply(p,params)
        err=independent(inner,y[tr],e,p,params,result)
        for m,i in (("T0",4),("T1",EPOCHS.index(e))):
            np.testing.assert_array_equal(p[:,i].argmax(1),result[m].argmax(1))
        for name,val in result.items():
            assert np.isnan(probs[name][held]).all()
            probs[name][held]=val
        save_once(dest/f"params{k}.json",params)
        audits.append(dict(budget=b,seed=s,head=h,fold=k,train=len(tr),held=len(held),
                           selected=e,dr3_lambda=params["lambda"][3],max_abs_diff=err))
    np.savez(dest/"probs.npz",**probs)
    return (y,raw,probs),audits


def crosscheck(groups):
    scores={}
    with (OUT/"metrics.csv").open(encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            scores[int(r["budget"]),int(r["seed"]),r["head"],r["method"]]=r
    assert len(scores)==180
    qualified=net=changed=0
    for key,(y,raw,probs) in groups.items():
        counts={}
        for name,p in {**probs,**{f"epoch{e}":raw[:,j] for j,e in enumerate(EPOCHS)}}.items():
            row=scores[(*key,name)]
            cm=np.zeros((5,5),int)
            np.add.at(cm,(y,p.argmax(1)),1)
            hits=cm.trace()
            f1=(2*cm.diagonal()/(cm.sum(0)+cm.sum(1))).mean()
            assert int(row["hits"])==hits and abs(f1-float(row["macro_f1"]))<1e-6
            assert abs(float(row["accuracy"])-hits/len(y))<1e-6
            assert all(cm[i,i]==int(row[f"hits{i}"]) for i in range(5))
            counts[name]=(hits,f1,cm[3,3])
        if key[0]==10 and key[2]=="C-Match":
            a,b=counts["T5"],counts["T0"]
            qualified+=int(a[0]>=b[0]-2 and any(i>j for i,j in zip(a,b)))
            net+=int(a[0]-counts["T2"][0])
            changed+=int((probs["T5"].argmax(1)!=probs["T2"].argmax(1)).sum())
    rec=read(OUT/"trigger.json")
    assert (qualified,net,changed)==(rec["qualifying_seeds"],rec["total_t5_minus_t2_hits"],
                                   rec["total_t5_vs_t2_disagreements"])
    assert rec["proceed"]==(qualified>=2 and net>=0 and changed>0)
    return rec


def main():
    environment()
    checks()
    prepared=read(RUN/"prepared.json")
    verify(prepared["files"])
    assert len(prepared["files"])==72
    files=[*Path("scripts").glob("stage66_*.py"),RUN/"inputs.json",RUN/"prepared.json"]
    save_once(RUN/"locked.json",{str(p):digest(p) for p in files})
    start=time.perf_counter()
    groups={}
    audits=[]
    for key in KEYS:
        groups[key],rows=merge(key)
        audits.extend(rows)
        if len(groups)==1:
            sample=time.perf_counter()-start
            assert sample*12<43200
    assert len(audits)==60
    metrics.validate(groups)
    table(OUT/"fold_audit.csv",audits)
    if not (OUT/"trigger.json").exists():
        metrics.report(groups,OUT)
    rec=crosscheck(groups)
    verify(read(RUN/"locked.json"))
    save_once(RUN/"g2.json",dict(proceed=rec["proceed"],sample_seconds=sample,
              seconds=time.perf_counter()-start,files={str(p):digest(p) for p in
              [*(RUN/"oof").rglob("*"),*OUT.glob("*")] if p.is_file()}))
    print(rec)


if __name__=="__main__":
    main()
