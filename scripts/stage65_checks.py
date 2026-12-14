"""Synthetic isolation checks for Stage 6.5, no real evaluation data."""
import sys
from pathlib import Path
import tempfile
sys.path.insert(0,str(Path(__file__).resolve().parent))
import numpy as np
import torch
from stage65_train import select, fit, EPOCHS, gs, RUN, save_once, environment
from stage65_review import guard
from stage65_eval import validate, VALIDATION_SUPPORT, METHODS
from stage65_setup import GROUPS


def rejected(fn,*args):
    try:
        fn(*args)
    except (ValueError,AssertionError):
        return
    raise RuntimeError("Missing rejection")


class Fake:
    device=torch.device("cpu")
    train=np.arange(100)
    ids=np.array([str(i) for i in train])
    rng=torch.Generator().manual_seed(1)
    g=torch.randn(100,384,generator=rng)
    x=torch.randn(100,4,384,generator=rng)

    def batch(self,name,idx,valid=False):
        assert not valid
        return self.g[idx],self.x[idx]


def run():
    environment()
    guard({"sha":"x"},{"sha":"x"},False)
    rejected(guard,{"sha":"x"},{"sha":"y"},False)
    rejected(guard,{}, {},True)
    y=np.repeat(np.arange(5),VALIDATION_SUPPORT)
    m={key:dict.fromkeys(METHODS,np.full((421,5),.2)) for key in GROUPS}
    ids=np.arange(421)
    validate(y,ids,m)
    rejected(validate,y,ids*0,m)
    rejected(validate,y*0,ids,m)
    del m[10,17]["C-Match_E"]
    rejected(validate,y,ids,m)
    p=torch.softmax(torch.tensor([[1e6,-1e6,0.,0.,0.]]),1).numpy()
    assert np.isfinite(p).all() and p.argmax()==0
    t=dict.fromkeys(EPOCHS,np.full((421,5),.2))
    assert select(y,t)["selected"]==10 and select(y,t)["scores"][0]["hits"]==216
    t[100]=np.full((421,5),np.nan)
    rejected(select,y,t)
    y=np.repeat(np.arange(5),[16,18,20,22,24])
    folds=gs.stratified(y,65,5)
    records=[]
    with tempfile.TemporaryDirectory(dir=RUN) as tmp:
        for trial in (0,1):
            target=y.copy()
            if trial:
                target[folds==0]=(target[folds==0]+1)%5
            probs={e:np.full((100,5),np.nan) for e in EPOCHS}
            for j,a,h in gs.splits(target,folds,65,0):
                inner=target.copy()
                if trial:
                    inner[h]=(inner[h]+1)%5
                pred=fit(Fake(),"C-Match",inner[a],a,.25,165+j,h,.01,Path(tmp)/str(trial)/str(j))
                for e in EPOCHS:
                    probs[e][h]=pred[e]
            tr=np.flatnonzero(folds!=0)
            held=np.flatnonzero(folds==0)
            choice=select(target[tr],{e:p[tr] for e,p in probs.items()})
            outer=fit(Fake(),"C-Match",target[tr],tr,.25,65,held,.01,Path(tmp)/str(trial)/"outer")
            records.append((choice,outer))
            rejected(fit,Fake(),"C-Match",target[tr],tr,.25,65,tr,.01,Path(tmp)/"bad")
    assert records[0][0]==records[1][0]
    for e in EPOCHS:
        np.testing.assert_array_equal(records[0][1][e],records[1][1][e])
    save_once(RUN/"synthetic.json",dict(tie_hits=216,earliest=10,
              outer_selection=records[0][0],outer_perturbation="identical",guard="passed"))
    print("Synthetic checks passed")


if __name__=="__main__":
    run()
