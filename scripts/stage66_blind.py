"""Replay final heads without validation labels after the OOF gate."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import shutil
from time import perf_counter as now
import numpy as np
import torch
from stage66_inputs import (RUN,OUT,KEYS,PREV,paths,environment,read,save_once,
                            digest,verify,cd,old,EPOCHS,table)
import stage66_fusion as fusion
from stage66_verify import verify as independent


def compare(p,q):
    assert p.shape==q.shape==(421,5)
    np.testing.assert_array_equal(p.argmax(1),q.argmax(1))
    diff=float(np.max(abs(p-q)))
    assert diff<=1e-6,diff
    return diff


def cache_for_eval():
    cache=object.__new__(cd.Cache)
    cache.device=torch.device("cuda")
    cache.run=old.RUN
    with np.load(cd.FEATURES) as z:
        cache.ids=z["image_ids"]
        cache.g=torch.tensor(z["features"],dtype=torch.float32,device=cache.device)
    assert len(set(cache.ids))==2804 and torch.isfinite(cache.g).all()
    root=old.RUN/"tokens"
    audit=root/"audit.json"
    assert digest(audit)==read(old.RUN/"sealed.json")[str(audit)]
    np.testing.assert_array_equal(cache.ids[:2383],np.load(root/"train_ids.npy"))
    cache.train=torch.tensor(np.load(root/"train.npy",mmap_mode="r")[:32].copy(),device=cache.device)
    assert torch.isfinite(cache.train).all()
    cache.valid=cache.load("valid",421)
    return cache


def resources():
    free=torch.cuda.mem_get_info()[0]
    assert free>=2**30 and shutil.disk_usage(".").free>=2**30
    return free


@torch.inference_mode()
def main():
    start=now()
    environment()
    assert not (RUN/"sealed.json").exists() and not (RUN/"unseal.json").exists()
    verify(read(RUN/"locked.json"))
    verify(read(RUN/"prepared.json")["files"])
    gate=read(RUN/"g2.json")
    verify(gate["files"])
    assert gate["proceed"]
    sources=read(RUN/"inputs.json")
    seal=PREV/"sealed.json"
    assert digest(seal)==sources[str(seal)]
    hashes=read(seal)
    params={}
    for key in KEYS:
        _,folder=paths(*key)
        with np.load(folder/"train.npz") as z:
            params[str(key)]=fusion.estimate(z["pooled"].astype(float),z["y"],int(z["epoch"]))
    fp=RUN/"final_params.json"
    save_once(fp,params)
    save_once(RUN/"blind_lock.json",{str(p):digest(p) for p in
              (fp,RUN/"g2.json",Path("scripts/stage66_blind.py"))})
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    resources()
    cache=cache_for_eval()
    ids=cache.ids[2383:]
    loaded=now()-start
    print("Ready",loaded,flush=True)
    bench={}
    records=[]
    dest=RUN/"blind"
    dest.mkdir(exist_ok=True)
    for key in KEYS:
        tick=now()
        b,s,h=key
        folder,src=paths(*key)
        with np.load(src/"train.npz") as z:
            y,pool,e=z["y"],z["pooled"].astype(float),int(z["epoch"])
        raw=[]
        diffs=[]
        sizes=[]
        torch.cuda.reset_peak_memory_stats()
        for epoch in EPOCHS:
            path=folder/"final/F"/f"{epoch}.pth"
            assert digest(path)==sources[str(path)]==hashes[str(path)]
            sizes.append(path.stat().st_size)
            def load():
                model=cd.network(h,y,s,cache.device)
                model.load_state_dict(torch.load(path,map_location="cpu",weights_only=True)["state"])
                return model.eval()
            if h not in bench:
                model=load()
                index=torch.arange(32,device=cache.device)
                for i in range(55):
                    if i==5:
                        torch.cuda.synchronize()
                        t=now()
                    model(*cache.batch(h,index)).softmax(1)
                torch.cuda.synchronize()
                bench[h]=(now()-t)/50/32*1000
                assert loaded+bench[h]*421*120/1000<43200
                del model
            pred=cd.predict(cache,load()).numpy()
            diffs.append(compare(pred,cd.predict(cache,load()).numpy()))
            raw.append(pred)
        raw=np.stack(raw,axis=1).astype(float)
        par=params[str(key)]
        result=fusion.apply(raw,par)
        err=independent(pool,y,e,raw,par,result)
        prior=PREV/"scores"/f"{b}_{s}.npz"
        assert digest(prior)==hashes[str(prior)]
        with np.load(prior) as z:
            np.testing.assert_array_equal(z["ids"],ids)
            f=compare(result["T0"],z[h+"_F"])
            a=compare(result["T1"],z[h+"_E"])
        np.savez(dest/f"{b}_{s}_{h}.npz",ids=ids,raw=raw,**result)
        rec=dict(budget=b,seed=s,head=h,epoch=e,alias=e==100,reload=max(diffs),
                 prior_F=f,prior_E=a,independent=err,peak_bytes=torch.cuda.max_memory_allocated(),
                 free_bytes=resources(),ms_one_head_image=bench[h],ms_five_head_image=5*bench[h],
                 checkpoint_bytes=sizes[-1],five_checkpoint_bytes=sum(sizes),seconds=now()-tick)
        records.append(rec)
        print(key,rec["seconds"],err,flush=True)
        assert loaded+12*rec["seconds"]<43200
    table(OUT/"blind.csv",records)
    save_once(RUN/"blind.json",dict(seconds=now()-start,setup_seconds=loaded,
              files={str(p):digest(p) for p in [*dest.glob("*.npz"),OUT/"blind.csv"]}))


if __name__=="__main__":
    main()
