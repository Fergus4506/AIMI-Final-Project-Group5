"""Recheck the Stage 6.7 stop and complete the prespecified 10% supplement."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import csv
from time import perf_counter
import numpy as np
from stage67_audit import (RUN,OUT,HEAD,SOURCE,SEEDS,REFS,read,verify,environment,
    paths,training,table,digest,save_once,rules,fusion)
from stage67_verify import check


def review_a():
    with (OUT/"diagnosis.csv").open(encoding="utf-8-sig") as f:
        records=list(csv.DictReader(f))
    assert len(records)==6
    upper={10:[],40:[]}
    for rec in records:
        b,s=int(rec["budget"]),int(rec["seed"])
        y,_,_,raw=training(b,s)
        with np.load(SOURCE/"oof"/str(b)/str(s)/HEAD/"probs.npz") as z:
            p=z["T5"]
        counts=dict(U=0,risk2=0,eligible=0,U_any=0,other=0,outside_band=0,miss_any=0)
        for label,row,epochs in zip(y,p,raw):
            i,j=sorted(range(5),key=lambda c:(-row[c],c))[:2]
            pair={i,j}=={2,3}
            ratio=row[3]/(row[2]+row[3])
            ok=pair and .42<=ratio<=.58
            counts["eligible"]+=int(ok)
            counts["risk2"]+=int(ok and label==i==2)
            if label==3 and i!=3:
                hit=3 in epochs.argmax(1)
                counts["miss_any"]+=int(hit)
                counts["U_any"]+=int(ok and hit)
                counts["U" if ok else "outside_band" if pair else "other"]+=1
        for k,v in counts.items():
            assert int(rec[k])==v,(b,s,k)
        upper[b].append(counts["U"])
    assert all(len(v)==3 for v in upper.values())
    return upper


def compute(b,s,folds):
    y,f,_,raw=training(b,s)
    dest=RUN/"supplement"/str(b)/str(s)
    dest.mkdir(parents=True,exist_ok=True)
    _,src=paths(b,s,HEAD)
    with np.load(SOURCE/"oof"/str(b)/str(s)/HEAD/"probs.npz") as z:
        refs={m:z[m] for m in REFS}
    pred={m:p.argmax(1) for m,p in refs.items()}
    scores={}
    seen=np.zeros(len(y),int)
    for k in range(5):
        with np.load(src/f"{k}.npz") as z:
            tr,held,inner,e=z["tr"],z["held"],z["inner"].astype(float),int(z["epoch"])
        assert not np.intersect1d(tr,held).size
        seen[held]+=1
        def estimate(labels):
            weights=fusion.estimate(inner,labels[tr],e)
            train=fusion.apply(inner,weights)["T5"]
            test=fusion.apply(raw[held],weights)["T5"]
            params=rules.fit(inner,labels[tr],train)
            return train,test,params,rules.apply(raw[held],test,params)
        train,test,params,result=estimate(y)
        np.testing.assert_allclose(test,refs["T5"][held],atol=1e-6,rtol=0)
        assert check(inner,y[tr],train,raw[held],test,params,result)
        assert abs(sum(params["weights"])-1)<1e-6 and min(params["weights"])>=0
        alt=y.copy()
        alt[held]=(alt[held]+1)%5
        _,test2,params2,res2=estimate(alt)
        assert params==params2
        np.testing.assert_array_equal(test,test2)
        for name,value in result.items():
            np.testing.assert_array_equal(value,res2[name])
            target=pred if name.startswith(("B","F")) else scores
            target.setdefault(name,np.zeros(len(y),dtype=value.dtype))[held]=value
        save_once(dest/f"fold{k}.json",params)
        folds.append(dict(budget=b,seed=s,fold=k,tau=params["tau"],fallback=params["fallback"],
            eligible=result["mask"].sum(),zero_pairs=sum(params["zero_pairs"]),
            **{f"{q}{i}":v for q in ("weights","R") for i,v in enumerate(params[q])}))
    assert (seen==1).all()
    np.testing.assert_array_equal(pred["T5"],pred["B0"])
    np.savez(dest/"scores.npz",**pred,**scores)
    return y,pred,scores["mask"]


def metrics(y,a):
    cm=np.bincount(5*y.astype(int)+a,minlength=25).reshape(5,5)
    n,d,h=cm.sum(1),cm.sum(0),cm.diagonal()
    row=dict(hits=h.sum(),accuracy=h.sum()/len(y),macro_f1=(2*h/(n+d)).mean(),
             severe=(np.abs(a-y.astype(int))>=2).sum(),dr2_to_3=cm[2,3],dr3_to_2=cm[3,2],
             dr3_to_4=cm[3,4],dr4_to_3=cm[4,3])
    f1=[]
    for g in range(5):
        tp=((y==g)&(a==g)).sum()
        actual=(y==g).sum()
        guess=(a==g).sum()
        assert (tp,actual,guess)==(h[g],n[g],d[g])
        f1.append(2*tp/(actual+guess))
        row.update({f"hits{g}":tp,f"predicted{g}":guess,f"recall{g}":tp/actual,
                    f"precision{g}":tp/max(1,guess)})
    assert abs(np.mean(f1)-row["macro_f1"])<1e-12
    return row,cm


def main():
    start=perf_counter()
    environment()
    audit=read(RUN/"audit.json")
    verify(audit["hashes"])
    verify(read(RUN/"inputs.json"))
    upper=review_a()
    u=upper[40]
    assert u==audit["U"] and audit["proceed"]==(sum(u)>=7 and sum(x>0 for x in u)>=2)
    if audit["proceed"]:
        raise RuntimeError("40% requires the main branch, not the stopping path")
    assert not (RUN/"unseal.json").exists()
    print("Confirmed upper bounds",upper)
    folds,results,matrices=[],[],[]
    for s in SEEDS:
        y,pred,mask=compute(10,s,folds)
        base=pred["T5"]
        ref,_=metrics(y,base)
        for m,a in pred.items():
            changed=a!=base
            if m not in REFS:
                assert not changed[~mask].any()
                assert np.all(a[changed]+base[changed]==5)
                assert np.isin(a[changed],[2,3]).all()
            r,cm=metrics(y,a)
            tags=dict(budget=10,seed=s,method=m)
            for i,row in enumerate(cm):
                matrices.append(dict(**tags,truth=i,**{f"pred{j}":v for j,v in enumerate(row)}))
            saved=changed&(a==y)
            harmed=changed&(base==y)
            assert r["hits"]-ref["hits"]==saved.sum()-harmed.sum()
            for g in range(5):
                r[f"saved{g}"]=(saved&(y==g)).sum()
                r[f"harmed{g}"]=(harmed&(y==g)).sum()
                assert r[f"hits{g}"]-ref[f"hits{g}"]==r[f"saved{g}"]-r[f"harmed{g}"]
            potential=((y==3)&(base==2)&mask).sum()
            results.append(dict(**tags,**r,changes=changed.sum(),saved=saved.sum(),harmed=harmed.sum(),
                rescue_rate=r["saved3"]/potential if potential and m not in REFS else "N/A",
                **{"delta_"+q:r[q]-ref[q] for q in ("hits","accuracy","macro_f1","recall2",
                                                     "recall3","precision3","severe")}))
    assert len(folds)==15 and len(results)==39 and len(matrices)==195
    table(OUT/"thresholds.csv",folds)
    table(OUT/"supplement.csv",results)
    table(OUT/"confusion.csv",matrices)
    summary=[]
    for m in sorted({r["method"] for r in results}):
        rows=[r for r in results if r["method"]==m]
        hits=sum(r["hits"] for r in rows)
        h3=sum(r["hits3"] for r in rows)
        p3=sum(r["predicted3"] for r in rows)
        diff=[r["saved3"]-r["harmed3"] for r in rows]
        summary.append(dict(method=m,hits=hits,accuracy=hits/714,macro_f1=np.mean([r["macro_f1"] for r in rows]),
            recall2=sum(r["hits2"] for r in rows)/189,hits3=h3,recall3=h3/36,precision3=h3/max(1,p3),
            severe=sum(r["severe"] for r in rows),changed=sum(r["changes"] for r in rows),
            up=sum(x>0 for x in diff),tie=diff.count(0),down=sum(x<0 for x in diff)))
    table(OUT/"summary.csv",summary)
    verify(audit["hashes"])
    files=[*RUN.rglob("*.npz"),*RUN.rglob("*.json"),*Path("scripts").glob("stage67_*.py")]
    save_once(RUN/"locked.json",{str(p):digest(p) for p in files if p.name!="locked.json"})
    save_once(OUT/"integrity.json",dict(reason="G2 A: insufficient eligible DR3 misses",U40=u,U10=upper[10],
        minimum=7,supplement=True,unsealed=False,independent=True,seconds=perf_counter()-start,
        audit_seconds=audit["seconds"],seal=digest(RUN/"locked.json"),
        results={p.name:digest(p) for p in OUT.glob("*.csv")}))
    print("10% supplement verified, no validation access")


if __name__=="__main__":
    main()
