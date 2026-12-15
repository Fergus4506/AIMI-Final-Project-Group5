"""Verify selected Stage 6.5 checkpoints and export training-only fold probabilities."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from concurrent.futures import ThreadPoolExecutor
import hashlib
from types import SimpleNamespace
import time
import numpy as np
import torch
from stage65_setup import old, cd, read, digest, environment, save_once, verify, GROUPS, EPOCHS
from stage65_resume import RUN as PREV, OUT as PRIOR_REPORT, gs
from stage65_replay import inspect, choice
from stage64_review import table

RUN=old.BASE/"stage6_6/run01"
OUT=old.OUT.parents[1]/"stage6_6/run01"
HEADS=("C-Match","D-Count")
KEYS=[(b,s,h) for b,s in GROUPS for h in HEADS]


def paths(b,s,h):
    part=Path(str(b))/str(s)/h
    return PREV/"fit"/part,RUN/"folds"/part


def checked(folder,y,tr,held,rows,g,seed,h,ids):
    # Stage 6.5 verifier reconstructs the complete minibatch order and checks
    # counts, loss, steps, labels, row identities, alpha and class weights.
    probs,_=inspect(folder,y,tr,held,rows,g,seed,h,.01)
    for epoch in EPOCHS:
        ident=torch.load(folder/f"{epoch}.pth",map_location="cpu",weights_only=True)["metadata"]["identity"]
        for key,idx in (("train",tr),("held",held)):
            sha=None if idx is None else hashlib.sha256("\0".join(ids[rows[idx]]).encode()).hexdigest()
            assert ident[key+"_ids_sha256"]==sha
    if held is not None:
        return np.stack([probs[e] for e in EPOCHS],axis=1)


def inputs(cache,b,s,h,records):
    folder,dest=paths(b,s,h)
    dest.mkdir(exist_ok=True,parents=True)
    _,y,f,rows,gamma=cd.group(cache,b,s)
    pooled=np.full((len(y),5,5),np.nan,np.float32)
    for k in range(5):
        sub=folder/f"outer{k}"
        tr=np.flatnonzero(f!=k)
        held=np.flatnonzero(f==k)
        q=np.full_like(pooled,np.nan)
        for j,a,v in gs.splits(y,f,s,k):
            meta=read(gs.path_for(b,s,k,j))
            assert meta["rows"]==a.tolist() and meta["held_rows"]==v.tolist()
            assert meta["labels"]==y[a].tolist()
            np.testing.assert_array_equal(np.sort(np.r_[a,v]),tr)
            assert np.isnan(q[v]).all()
            q[v]=checked(sub/f"inner{j}",y,a,v,rows,gs.get_gamma(b,s,k,j),s+100+3*k+j,h,cache.ids)
        assert np.isfinite(q[tr]).all() and np.isnan(q[held]).all()
        epoch=choice(sub,y[tr],{e:q[tr,i] for i,e in enumerate(EPOCHS)},dict(budget=b,seed=s,head=h,fold=k),records)
        p=checked(sub/"F",y,tr,held,rows,gamma[k],s+k,h,cache.ids)
        pooled[held]=p
        np.savez(dest/f"{k}.npz",tr=tr,held=held,inner=q[tr],outer=p,epoch=epoch)
    assert np.isfinite(pooled).all()
    final=choice(folder,y,{e:pooled[:,i] for i,e in enumerate(EPOCHS)},dict(budget=b,seed=s,head=h,fold=5),records)
    checked(folder/"final/F",y,np.arange(len(y)),None,rows,gamma[5],s,h,cache.ids)
    np.savez(dest/"train.npz",y=y,folds=f,rows=rows,epoch=final,pooled=pooled)


def main():
    environment()
    start=time.perf_counter()
    seal=PREV/"sealed.json"
    assert digest(seal)==read(PRIOR_REPORT/"integrity.json")["seal"]
    manifest=read(seal)
    expected=[]
    for b,s,h in KEYS:
        base,_=paths(b,s,h)
        for k in range(5):
            fold=base/f"outer{k}"
            expected.append(fold/"choice.json")
            for arm in ("inner0","inner1","inner2","F"):
                expected.extend(fold/arm/f"{e}.pth" for e in EPOCHS)
        expected.append(base/"choice.json")
        expected.extend(base/"final/F"/f"{e}.pth" for e in EPOCHS)
    assert len({x for x in expected if x.suffix==".pth"})==1260
    expected.extend((PREV/"gamma").rglob("*.json"))
    expected.extend([PREV/"sources.json",PREV/"train_lock.json"])
    required={str(p):manifest[str(p)] for p in expected}
    with ThreadPoolExecutor(max_workers=4) as pool:
        for p,sha in zip(expected,pool.map(digest,expected)):
            assert sha==required[str(p)],p
    legacy=read(old.RUN/"sealed.json")
    assert digest(old.RUN/"sealed.json")==read(old.OUT/"integrity.json")["seal"]
    for b,s in GROUPS:
        p=old.RUN/"A"/str(b)/str(s)/"gamma.json"
        required[str(p)]=legacy[str(p)]
        assert digest(p)==required[str(p)]
    verify(read(old.RUN/"sources.json"))
    verify(read(PREV/"train_lock.json"))
    with np.load(cd.FEATURES) as z:
        cache=SimpleNamespace(ids=z["image_ids"],run=old.RUN)
    assert len(set(cache.ids))==2804
    lock=[seal,PRIOR_REPORT/"integrity.json",old.RUN/"sources.json",*old.DOCS.glob("4[678]*md"),
          *RUN.glob("env/*"),Path("scripts/stage66_inputs.py")]
    required.update({str(p):digest(p) for p in lock})
    save_once(RUN/"inputs.json",required)
    print("1260 states verified",time.perf_counter()-start,flush=True)
    records=[]
    timings=[]
    for b,s,h in KEYS:
        tick=time.perf_counter()
        inputs(cache,b,s,h,records)
        seconds=time.perf_counter()-tick
        assert seconds*len(KEYS)<43200
        timings.append(dict(budget=b,seed=s,head=h,seconds=seconds))
        print(b,s,h,seconds,flush=True)
    table(OUT/"epoch_replay.csv",records)
    save_once(RUN/"prepared.json",dict(timings=timings,seconds=time.perf_counter()-start,
              files={str(p):digest(p) for p in (RUN/"folds").rglob("*.npz")}))
    print("training folds ready")


if __name__=="__main__":
    main()
