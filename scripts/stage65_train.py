"""Fit nested Stage 6.5 trajectories. Never read validation labels."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import time
import numpy as np
import torch
from stage65_setup import (cd, old, RUN, OUT, GROUPS, NAMES, EPOCHS, read, save_once,
                           digest, environment, gpu, verify)
import stage65_gamma as gs
from stage65_fit import fit


def select(y, predictions):
    scores = []
    for e in EPOCHS:
        p = predictions[e]
        assert p.shape==(len(y),5) and np.isfinite(p).all() and p.min()>=0
        np.testing.assert_allclose(p.sum(1),1,atol=1e-6,rtol=0)
        matrix = np.bincount(5*y+p.argmax(1),minlength=25).reshape(5,5)
        n = matrix.sum(1)
        assert min(n)>0
        hit = matrix.diagonal()
        scores.append(dict(epoch=e,hits=int(hit.sum()),macro_f1=float(np.mean(2*hit/(n+matrix.sum(0)))),
                           ce=float(-np.log(p[np.arange(len(y)),y].astype(float).clip(1e-12)).mean()),
                           **{f"recall{i}":float(hit[i]/n[i]) for i in range(5)}))
    best = max(scores,key=lambda r:(r["hits"],r["macro_f1"],-r["epoch"]))
    ties = [r for r in scores if r["hits"]==best["hits"]]
    reason = "hits" if len(ties)==1 else ("macro_f1" if sum(r["macro_f1"]==best["macro_f1"] for r in ties)==1 else "earliest")
    return dict(selected=best["epoch"],reason=reason,scores=scores)


def blanks(n):
    return {e:np.full((n,5),np.nan,np.float32) for e in EPOCHS}


def train(cache,b,s,name):
    base = RUN/"fit"/str(b)/str(s)/name
    ids,y,folds,rows,gamma=cd.group(cache,b,s)
    with np.load(old.RUN/name[0]/str(b)/str(s)/"scores.npz") as z:
        np.testing.assert_array_equal(z["y"],y)
        np.testing.assert_array_equal(z["folds"],folds)
        np.testing.assert_array_equal(z["ids"],ids)
        original=z["oof_"+name]
    pooled=blanks(len(y))
    decisions=[]
    for k in range(5):
        dest=base/f"outer{k}"
        tr=np.flatnonzero(folds!=k)
        held=np.flatnonzero(folds==k)
        q=blanks(len(y))
        for j,a,h in gs.splits(y,folds,s,k):
            mark=gs.path_for(b,s,k,j).with_suffix(".sha.json")
            for _ in range(1200):
                if mark.exists():
                    break
                time.sleep(1)
            assert mark.exists(),mark
            g=gs.get_gamma(b,s,k,j)
            assert read(gs.path_for(b,s,k,j))["labels"]==y[a].tolist()
            preds=fit(cache,name,y[a],rows[a],g,s+100+3*k+j,rows[h],.01,dest/f"inner{j}")
            for e,p in preds.items():
                assert np.isnan(q[e][h]).all()
                q[e][h]=p
        decision=select(y[tr],{e:p[tr] for e,p in q.items()})
        save_once(dest/"choice.json",decision)
        decisions.append(decision["selected"])
        for arm,wd in (("F",.01),("W",.1)):
            preds=fit(cache,name,y[tr],rows[tr],gamma[k],s+k,rows[held],wd,dest/arm)
            if arm=="F":
                np.testing.assert_array_equal(preds[100].argmax(1),original[held].argmax(1))
                for e,p in preds.items():
                    pooled[e][held]=p
        assert torch.cuda.mem_get_info()[0]>=2**30
        print(b,s,name,k,decision["selected"],flush=True)
    final=select(y,pooled)
    save_once(base/"choice.json",final)
    for arm,wd in (("F",.01),("W",.1)):
        fit(cache,name,y,rows,gamma[5],s,None,wd,base/"final"/arm)
    print("completed",b,s,name,decisions,final["selected"],flush=True)


def pilot(cache):
    # Unlabeled reproduction only. No candidate-selection input.
    ids,y,folds,rows,gamma=cd.group(cache,10,17)
    for name in NAMES[:2]:
        base=RUN/"fit"/"10"/"17"/name
        with np.load(old.RUN/"C/10/17/scores.npz") as z:
            for k in range(6):
                tr=folds!=k
                h=rows[~tr] if k<5 else None
                path=base/(f"outer{k}" if k<5 else "final")/"F"
                seed=17+k if k<5 else 17
                p=fit(cache,name,y[tr],rows[tr],gamma[k],seed,h,.01,path)[100]
                if k==5:
                    model=cd.network(name,y,17,cache.device)
                    model.load_state_dict(torch.load(path/"100.pth",map_location="cpu",weights_only=True)["state"])
                    p=cd.predict(cache,model).numpy()
                hist=z["oof_"+name][~tr] if k<5 else z[name]
                np.testing.assert_array_equal(p.argmax(1),hist.argmax(1))
                print("pilot",name,k,float(np.abs(p-hist).max()),flush=True)


if __name__=="__main__":
    environment()
    verify(read(RUN/"sources.json"))
    assert read(RUN/"calibration.json")["ok"]
    assert not (RUN/"sealed.json").exists()
    paths = [Path(__file__),Path("scripts/stage65_fit.py"),Path("scripts/stage65_gamma.py")]
    save_once(RUN/"train_lock.json",{str(p):digest(p) for p in paths})
    cache=gpu(True)
    pilot(cache)
    for b,s in GROUPS:
        for name in NAMES:
            train(cache,b,s,name)
    verify(read(RUN/"train_lock.json"))
    print("Training complete",flush=True)
