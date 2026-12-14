"""Audit all checkpoint identities and recompute selections before blind inference."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import numpy as np
import torch
from stage65_resume import RUN, OUT
from stage65_setup import (cd, old, GROUPS, NAMES, EPOCHS, read,
                           save_once, digest, environment, gpu, verify)
from stage64_review import table
import stage65_gamma as gs


def load_state(folder,e):
    return torch.load(folder/f"{e}.pth",map_location="cpu",weights_only=True)


def inspect(folder,y,tr,held,rows,g,seed,name,wd):
    cnt=np.bincount(y[tr],minlength=5)
    assert cnt.min()>0
    w=(len(tr)/(5*cnt))**g
    w/=np.average(w,weights=cnt)
    rng=np.random.default_rng(seed)
    orders=[cd.order_key(rng.permutation(rows[tr])) for _ in range(100)]
    probs={}
    for e in EPOCHS:
        ck=load_state(folder,e)
        m=ck["metadata"]
        i=m["identity"]
        assert m["epoch"]==e and m["order_sha256"]==orders[:e]
        assert i["name"]==name and i["weight_decay"]==wd and i["lr"]==.0005 and i["gamma"]==g
        assert i["seed"]==seed and i["train_sha256"]==cd.order_key(rows[tr])
        assert i["held_sha256"]==(None if held is None else cd.order_key(rows[held]))
        assert i["labels_sha256"]==cd.order_key(y[tr]) and i["counts"]==cnt.tolist()
        assert np.isfinite(m["loss"]).all() and m["steps"]==e*((len(tr)+31)//32)
        np.testing.assert_allclose(i["weights"],w,rtol=0,atol=1e-6)
        if name=="D-Count":
            np.testing.assert_allclose(i["alpha"],cnt/(cnt+len(tr)/5),rtol=0,atol=1e-6)
        if held is None:
            assert ck["probs"] is None
        else:
            probs[e]=ck["probs"].numpy()
            assert probs[e].shape==(len(held),5) and probs[e].min()>=0
            np.testing.assert_allclose(probs[e].sum(1),1,atol=1e-6,rtol=0)
    return probs,i["initial_sha256"]


def choice(folder,y,probs,tag,records):
    log=read(folder/"choice.json")
    ranking=[]
    assert [r["epoch"] for r in log["scores"]]==list(EPOCHS)
    for r in log["scores"]:
        p=probs[r["epoch"]]
        pred=p.argmax(1)
        hits=int((pred==y).sum())
        f1=[]
        for i in range(5):
            tp=((pred==i)&(y==i)).sum()
            f1.append(2*tp/((pred==i).sum()+(y==i).sum()))
            assert abs(tp/(y==i).sum()-r[f"recall{i}"])<=1e-6
        ce=-np.log(np.maximum(p[np.arange(len(y)),y].astype(float),1e-12)).mean()
        assert abs(ce-r["ce"])<=1e-6 and abs(np.mean(f1)-r["macro_f1"])<=1e-6 and hits==r["hits"]
        ranking.append((-hits,-np.mean(f1),r["epoch"]))
        records.append(dict(**tag,**r,selected=log["selected"],reason=log["reason"]))
    assert sorted(ranking)[0][2]==log["selected"]
    return log["selected"]


def replay(cache,folder,name,y,seed,epoch,h):
    state=load_state(folder,epoch)
    net=cd.network(name,y,seed,cache.device)
    net.load_state_dict(state["state"])
    p=cd.predict(cache,net,h).numpy()
    if h is None:
        other=cd.network(name,y,seed,cache.device)
        other.load_state_dict(load_state(folder,epoch)["state"])
        ref=cd.predict(cache,other).numpy()
    else:
        ref=state["probs"].numpy()
    np.testing.assert_array_equal(p.argmax(1),ref.argmax(1))
    np.testing.assert_allclose(p,ref,atol=1e-6,rtol=0)
    return p


def main():
    environment()
    verify(read(RUN/"train_lock.json"))
    verify(read(RUN/"cab_lock.json"))
    assert len(list((RUN/"fit").rglob("*.pth")))==4050
    assert not (RUN/"sealed.json").exists()
    cache=gpu(True)
    audit=[]
    results=[]
    for b,s in GROUPS:
        ids,y,folds,rows,gamma=cd.group(cache,b,s)
        output=dict(ids=ids)
        for name in NAMES:
            folder=RUN/"fit"/str(b)/str(s)/name
            with np.load(old.RUN/name[0]/str(b)/str(s)/"scores.npz") as archive:
                oof=archive["oof_"+name]
                final=archive[name]
            outer={e:np.full((len(y),5),np.nan) for e in EPOCHS}
            for k in range(6):
                tr=np.flatnonzero(folds!=k)
                h=np.flatnonzero(folds==k) if k<5 else None
                sub=folder/f"outer{k}" if k<5 else folder/"final"
                seed=s+k if k<5 else s
                if k<5:
                    q={e:np.full((len(y),5),np.nan) for e in EPOCHS}
                    for j,a,v in gs.splits(y,folds,s,k):
                        r=read(gs.path_for(b,s,k,j))
                        assert r["rows"]==a.tolist() and r["held_rows"]==v.tolist()
                        p,_=inspect(sub/f"inner{j}",y,a,v,rows,gs.get_gamma(b,s,k,j),s+100+3*k+j,name,.01)
                        for e in EPOCHS:
                            q[e][v]=p[e]
                else:
                    q=outer
                tag=dict(budget=b,seed=s,head=name,fold=k)
                chosen=choice(sub if k<5 else folder,y[tr],{e:v[tr] for e,v in q.items()},tag,audit)
                init=set()
                for arm,wd,early in (("F",.01,"E"),("W",.1,"EW")):
                    p,sha=inspect(sub/arm,y,tr,h,rows,gamma[k],seed,name,wd)
                    init.add(sha)
                    if k<5 and arm=="F":
                        for e in EPOCHS:
                            outer[e][h]=p[e]
                    for label,e in ((arm,100),(early,chosen)):
                        scores=replay(cache,sub/arm,name,y[tr],seed,e,None if k==5 else rows[h])
                        if k==5:
                            output[name+"_"+label]=scores
                        if label=="F":
                            prior=final if k==5 else oof[h]
                            if name=="C-CAB":
                                filename="final.pth" if k==5 else f"fold{k}.pth"
                                historic=old.RUN/"C"/str(b)/str(s)/name/filename
                                state=torch.load(historic,map_location="cpu",weights_only=True)
                                net=cd.network(name,y[tr],seed,cache.device)
                                net.load_state_dict(state["state"])
                                original=cd.predict(cache,net,None if k==5 else rows[h]).numpy()
                                np.testing.assert_array_equal(original.argmax(1),prior.argmax(1))
                                np.testing.assert_allclose(original,prior,atol=1e-6,rtol=0)
                            exploratory=name=="C-CAB" and b==40
                            if not exploratory:
                                np.testing.assert_array_equal(scores.argmax(1),prior.argmax(1))
                            results.append(dict(**tag,selected=chosen,rows=len(prior),
                                               exploratory=exploratory,
                                               disagreements=int((scores.argmax(1)!=prior.argmax(1)).sum()),
                                               max_probability_diff=float(abs(scores-prior).max())))
                assert len(init)==1
            print("audited",b,s,name,flush=True)
        dest=RUN/"scores"
        dest.mkdir(exist_ok=True)
        np.savez(dest/f"{b}_{s}.npz",**output)
    assert len(results)==180 and len(audit)==900
    table(OUT/"choices.csv",audit)
    table(OUT/"reproduction.csv",results)


if __name__=="__main__":
    main()
