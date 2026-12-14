"""Approved deterministic replacement for the entire 40% C-CAB block only."""
import os
os.environ["CUBLAS_WORKSPACE_CONFIG"]=":4096:8"
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import tempfile
import time
import torch
import numpy as np
from stage65_resume import RUN,OUT,t,setup,gs,save_once,verify,read,digest
from stage65_setup import cd,old
from stage64_review import table

NAME="C-CAB"


def deterministic():
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    torch.use_deterministic_algorithms(True)


def calibrate(cache):
    _,y,f,r,g=cd.group(cache,40,17)
    h=f==0
    folder=RUN/"cab_check"
    folder.mkdir(exist_ok=True)
    if (folder/"timing.json").exists():
        assert read(folder/"timing.json")["ok"]
        return
    timings=[]
    for wd in (.01,.1):
        m=cd.network(NAME,y[~h],17,cache.device)
        opt=torch.optim.AdamW(m.parameters(),lr=5e-4,weight_decay=wd)
        w=cd.weights(y[~h],g[0],cache.device)
        yi=torch.tensor(y[~h],device="cuda",dtype=torch.long)
        ix=torch.tensor(r[~h],device="cuda",dtype=torch.long)
        for j in range(55):
            if j==5:
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                start=time.perf_counter()
            cd.update(cache,m,opt,w,yi,ix,(torch.arange(32,device="cuda")+32*j)%len(yi))
        torch.cuda.synchronize()
        sec=time.perf_counter()-start
        timings.append(dict(wd=wd,seconds=sec,ips=1600/sec,peak=torch.cuda.max_memory_allocated(),
                            free=torch.cuda.mem_get_info()[0]))
    estimate=max(x["seconds"] for x in timings)/50*81*3000+81*max(x["io5"] for x in read(RUN/"calibration.json")["stats"])
    ok=estimate<=43200 and min(x["free"] for x in timings)>2**30
    save_once(folder/"timing.json",dict(timing=timings,estimate=estimate,ok=ok))
    assert ok
    print("Cab estimate",estimate,flush=True)


def train(cache,s):
    _,y,f,r,g=cd.group(cache,40,s)
    base=RUN/"fit/40"/str(s)/NAME
    pooled=t.blanks(len(y))
    for k in range(5):
        sub=base/f"outer{k}"
        tr=np.flatnonzero(f!=k)
        h=np.flatnonzero(f==k)
        q=t.blanks(len(y))
        for j,a,v in gs.splits(y,f,s,k):
            gamma=gs.get_gamma(40,s,k,j)
            preds=t.fit(cache,NAME,y[a],r[a],gamma,s+100+3*k+j,r[v],.01,sub/f"inner{j}")
            for e,p in preds.items():
                q[e][v]=p
        decision=t.select(y[tr],{e:p[tr] for e,p in q.items()})
        save_once(sub/"choice.json",decision)
        for arm,wd in (("F",.01),("W",.1)):
            p=t.fit(cache,NAME,y[tr],r[tr],g[k],s+k,r[h],wd,sub/arm)
            if arm=="F":
                for e,v in p.items():
                    pooled[e][h]=v
                if k==0 and s==17:
                    repeat=t.fit(cache,NAME,y[tr],r[tr],g[k],s+k,r[h],wd,RUN/"cab_check/repeat")
                    for e in p:
                        np.testing.assert_array_equal(p[e],repeat[e])
                    print("deterministic fold repeated exactly",flush=True)
        assert torch.cuda.mem_get_info()[0]>=2**30
        print(s,k,decision["selected"],flush=True)
    final=t.select(y,pooled)
    save_once(base/"choice.json",final)
    for arm,wd in (("F",.01),("W",.1)):
        t.fit(cache,NAME,y,r,g[5],s,None,wd,base/"final"/arm)
    print("completed",s,final["selected"],flush=True)


def main():
    setup.environment()
    assert not (RUN/"sealed.json").exists()
    verify(read(RUN/"train_lock.json"))
    save_once(RUN/"cab_lock.json",{str(Path(__file__)):digest(Path(__file__))})
    deterministic()
    cache=setup.gpu(False)
    calibrate(cache)
    for s in cd.SEEDS:
        train(cache,s)


if __name__=="__main__":
    main()
