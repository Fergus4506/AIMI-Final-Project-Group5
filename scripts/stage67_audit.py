"""Stage 6.7 source audit and training-only recoverability estimates."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter
from types import SimpleNamespace
import numpy as np
from stage66_inputs import (RUN as SOURCE,OUT as REPORT,PREV,PRIOR_REPORT,read,
    paths,environment,old,cd,gs,verify,save_once,table,digest,EPOCHS)
from stage66_oof import guard
import stage66_fusion as fusion
import stage67_rules as rules

RUN=SOURCE.parents[1]/"stage6_7/run01"
OUT=REPORT.parents[1]/"stage6_7/run01"
SEEDS=(17,42,2026)
HEAD="D-Count"
REFS=("T0","T2","T2c","T5")


def tests():
    rules.tests()
    ids=np.arange(421)
    for seal,current,used,keys,n in [({}, {},False,ids,120),({1:2},{1:3},False,ids,120),
        ({1:2},{1:2},True,ids,120),({1:2},{1:2},False,ids[::-1],120),
        ({1:2},{1:2},False,ids*0,120),({1:2},{1:2},False,ids,119)]:
        with np.testing.assert_raises(ValueError):
            guard(seal,current,used,keys,ids,n)
    p=np.full((5,5),.2)
    x=np.repeat(p[:,None,:],5,axis=1)
    for bad in ([0,0,0,0,1],[0,0,-1,2,0],[0,0,1,np.nan,0],[0,0,.7,.7,0]):
        with np.testing.assert_raises(ValueError):
            rules.fit(x,np.arange(5),np.tile(bad,(5,1)))
    a=rules.fit(x,np.arange(5),p)
    assert not rules.apply(x,p,a)["mask"].any()
    print("synthetic checks passed",flush=True)


def sources():
    seal=SOURCE/"sealed.json"
    assert digest(seal)==read(REPORT/"integrity.json")["seal"]
    prior=PREV/"sealed.json"
    assert digest(prior)==read(PRIOR_REPORT/"integrity.json")["seal"]
    expected=read(seal)
    assert digest(SOURCE/"inputs.json")==expected[str(SOURCE/"inputs.json")]
    files={name:h for name,h in expected.items() if HEAD in name or name.endswith("inputs.json")
           or Path(name).name.startswith("stage66_")}
    previous=read(prior)
    for name,h in read(SOURCE/"inputs.json").items():
        if HEAD in name or name.endswith("gamma.json") or name in previous and "gamma" in name:
            if name in previous:
                assert previous[name]==h
            files[name]=h
    assert sum(p.endswith(".pth") for p in files)==630
    verify(read(old.RUN/"sources.json"))
    files.update({str(p):digest(p) for p in [seal,prior,*old.DOCS.glob("5[123]*md"),
        *RUN.glob("env/*"),*Path("scripts").glob("stage67_*.py")]})
    with ThreadPoolExecutor(max_workers=4) as pool:
        for name,h in zip(files,pool.map(digest,map(Path,files))):
            assert h==files[name],name
    save_once(RUN/"inputs.json",files)


def training(b,s):
    _,src=paths(b,s,HEAD)
    with np.load(src/"train.npz") as z:
        return z["y"],z["folds"],z["rows"],z["pooled"].astype(float)


def replay(b,s,cache,records):
    _,src=paths(b,s,HEAD)
    y,f,rows,raw=training(b,s)
    _,labels,folds,indices,_=cd.group(cache,b,s)
    for a,v in ((labels,y),(folds,f),(indices,rows)):
        np.testing.assert_array_equal(a,v)
    assert (len(y),sum(y==2),sum(y==3))=={10:(238,63,12),40:(953,251,48)}[b]
    folder=SOURCE/"oof"/str(b)/str(s)/HEAD
    with np.load(folder/"probs.npz") as z:
        refs={m:z[m] for m in REFS}
    for k in range(5):
        start=perf_counter()
        with np.load(src/f"{k}.npz") as z:
            tr,held,inner,p,e=z["tr"],z["held"],z["inner"],z["outer"],int(z["epoch"])
        np.testing.assert_array_equal(tr,np.flatnonzero(f!=k))
        np.testing.assert_array_equal(held,np.flatnonzero(f==k))
        np.testing.assert_array_equal(raw[held],p)
        parts=[]
        for j,a,v in gs.splits(y,f,s,k):
            meta=read(gs.path_for(b,s,k,j))
            assert meta["rows"]==a.tolist() and meta["held_rows"]==v.tolist()
            assert meta["labels"]==y[a].tolist()
            np.testing.assert_array_equal(np.sort(np.r_[a,v]),tr)
            parts.extend(v)
        np.testing.assert_array_equal(np.sort(parts),tr)
        fitted=fusion.estimate(inner,y[tr],e)
        assert fitted==read(folder/f"params{k}.json")
        out=fusion.apply(p,fitted)
        err=0.
        for m in REFS:
            np.testing.assert_array_equal(out[m].argmax(1),refs[m][held].argmax(1))
            err=max(err,float(abs(out[m]-refs[m][held]).max()))
        assert err<=1e-6
        records.append(dict(budget=b,seed=s,fold=k,train=len(tr),held=len(held),
                            inner=len(parts),max_error=err,seconds=perf_counter()-start))
    return y,raw,rows,refs


def diagnose(b,s,y,raw,refs):
    base=refs["T5"]
    rank=np.argsort(-base,kind="stable")
    pred=rank[:,0]
    pair=(np.sort(rank[:,:2])==[2,3]).all(1)
    assert (base[:,2:4].sum(1)>0).all()
    score=base[:,3]/base[:,2:4].sum(1)
    mask=pair&(score>=.42)&(score<=.58)
    true=y==3
    miss=true&(pred!=3)
    anyhit=(raw.argmax(2)==3).any(1)
    u=miss&mask
    assert (pred[u]==2).all()
    return dict(budget=b,seed=s,dr3=true.sum(),hits=(true&~miss).sum(),miss=miss.sum(),
        any_hit=(true&anyhit).sum(),all_wrong=(true&~anyhit).sum(),
        miss_any=(miss&anyhit).sum(),eligible=mask.sum(),U=u.sum(),U_any=(u&anyhit).sum(),
        coverage=u.sum()/miss.sum(),outside_band=(miss&pair&~mask).sum(),
        other=(miss&~pair).sum(),risk2=((y==2)&mask&(pred==2)).sum(),
        to4=(true&(pred==4)).sum())


def main():
    environment()
    tests()
    start=perf_counter()
    sources()
    print("sources verified",perf_counter()-start,flush=True)
    with np.load(cd.FEATURES) as z:
        cache=SimpleNamespace(ids=z["image_ids"],run=old.RUN)
    assert len(set(cache.ids))==2804
    folds,stats,dist=[],[],[]
    subsets={}
    for b in (10,40):
        count=np.zeros((4,2),int)
        cm=np.zeros(5,int)
        for s in SEEDS:
            y,raw,rows,refs=replay(b,s,cache,folds)
            if b==10:
                subsets[s]=set(rows)
            else:
                assert subsets[s]<set(rows)
            for i,p in enumerate(refs.values()):
                a=p.argmax(1)
                count[i]+=[(a==y).sum(),((a==3)&(y==3)).sum()]
            cm+=np.bincount(refs["T5"][y==3].argmax(1),minlength=5)
            rec=diagnose(b,s,y,raw,refs)
            stats.append(rec)
            print(b,s,"U",rec["U"],"risk",rec["risk2"],flush=True)
            for m,p in {**refs,**{f"epoch{e}":raw[:,j] for j,e in enumerate(EPOCHS)}}.items():
                rank=np.argsort(-p,kind="stable")
                a=rank[:,0]
                score=p[:,3]/p[:,2:4].sum(1)
                for g in range(5):
                    idx=y==g
                    dist.append(dict(budget=b,seed=s,method=m,grade=g,n=idx.sum(),
                        **{f"pred{i}":(a[idx]==i).sum() for i in range(5)},
                        **{f"rank3_{i+1}":(rank[idx,i]==3).sum() for i in range(5)},
                        **{f"s{q}":np.percentile(score[idx],q) for q in (0,25,50,75,100)},
                        saved=((a==y)&(refs["T0"].argmax(1)!=y)&idx).sum(),
                        harmed=((a!=y)&(refs["T0"].argmax(1)==y)&idx).sum()))
        assert count.tolist()=={10:[[547,6],[557,4],[555,4],[547,5]],
                                40:[[2316,58],[2357,53],[2351,52],[2358,55]]}[b]
        assert cm.tolist()=={10:[0,3,15,5,13],40:[1,0,58,55,30]}[b]
        assert sum(r["any_hit"] for r in stats[-3:])=={10:7,40:75}[b]
    u=[int(v["U"]) for v in stats[-3:]]
    proceed=sum(u)>=7 and sum(a>0 for a in u)>=2
    table(OUT/"replay.csv",folds)
    table(OUT/"diagnosis.csv",stats)
    table(OUT/"distribution.csv",dist)
    save_once(RUN/"audit.json",dict(U=u,proceed=proceed,seconds=perf_counter()-start,
        hashes={str(p):digest(p) for p in [RUN/"inputs.json",*OUT.glob("*.csv")]}))
    print("40% proceed",proceed)


if __name__=="__main__":
    main()
