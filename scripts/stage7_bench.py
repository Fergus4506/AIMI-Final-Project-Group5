"""Disposable training-copy timings and resource checks."""
import sys
import os
import ctypes
import shutil
from pathlib import Path
from time import perf_counter
import numpy as np
import torch
from stage65_setup import cd, gpu, old, environment, digest, save_once
from stage7_data import manifest, group

RUN=old.BASE/"stage7/run01"


def main():
    environment()
    memory=(ctypes.c_ulonglong*8)()
    memory[0]=64
    assert ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(memory))
    weights=Path("models/stage6/run01/A1/student.pth")
    assert digest(weights)=="b7aac200a503d03eaa802f82e6b673bd91f74a96d91b2afed9b8f1322f8ec314"
    t=perf_counter()
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    cache=object.__new__(cd.Cache)
    cache.device=torch.device("cuda")
    with np.load(cd.FEATURES) as z:
        cache.g=torch.tensor(z["features"][:2383],device="cuda")
    # Benchmark using training copies only. Full cache hashes checked for formal runs.
    x=np.load(old.RUN/"tokens/train.npy",mmap_mode="r")
    cache.train=torch.tensor(x[:128].copy(),device="cuda")
    assert torch.isfinite(cache.train).all()
    load=perf_counter()-t
    print("loaded",load)
    train=manifest("train.csv")
    stats=[]
    for b in (5,100):
        y,folds,rows=group(train,b,17)
        rows=rows%128
        for name in ("C-Match","D-Mean","D-Count"):
            rec=cd.train(cache,name,y,rows,0,17,calibration=True)
            assert rec["free_bytes_after_warmup"]>2**30
            net=cd.network(name,y,17,cache.device).eval()
            index=torch.tensor(rows[:32],device=cache.device)
            with torch.inference_mode():
                for i in range(55):
                    if i==5:
                        torch.cuda.synchronize()
                        tick=perf_counter()
                    net(*cache.batch(name,index)).softmax(1)
                torch.cuda.synchronize()
            rec.update(budget=b,head=name,ms_image=(perf_counter()-tick)*1000/1600)
            stats.append(rec)
            print(rec)
    steps=sum(((n+31)//32)*100*3*(8 if n in (119,476,2383) else 6)
              for n in (119,238,476,953,2383))
    estimate=max(r["seconds_50_steps"] for r in stats)*steps/50
    assert estimate<43200 and shutil.disk_usage(".").free>10*2**30
    save_once(RUN/"env/bench.json",dict(load=load,stats=stats,steps_upper=steps,seconds_upper=estimate,
        cpu=os.cpu_count(),ram=memory[2],disk=shutil.disk_usage(".").free,
        torch=torch.__version__,numpy=np.__version__,modules=[torch.__file__,np.__file__],
        paths=sys.path,interpreter=sys.executable,version=sys.version))
    print("estimated training seconds",estimate)


if __name__=="__main__":
    main()
