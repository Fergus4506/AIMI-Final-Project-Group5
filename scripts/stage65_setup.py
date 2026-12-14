"""Stage 6.5: check frozen sources and measure disposable GPU workloads."""
from pathlib import Path
import sys
import time
import shutil
import tempfile
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import torch
import stage64_cd as cd
import stage64_sources as old
from stage64_sources import environment, digest, verify, save_once, GROUPS

RUN = old.BASE / "stage6_5/run01"
OUT = old.OUT.parents[1] / "stage6_5/run01"
NAMES = ("C-Match", "C-CAB", "C-Mean", "C-Class", "D-Count")
EPOCHS = (10,20,30,50,100)
read = old.previous.read


def sources():
    seal = old.RUN/"sealed.json"
    assert digest(seal) == read(old.OUT/"integrity.json")["seal"]
    files = {}
    for key, sha in read(seal).items():
        path = Path(key)
        if path.parts[0]=="scripts":
            path = old.RUN.parent/"run01_source"/path.name
            assert path.read_bytes().rstrip() == Path(key).read_bytes().rstrip()
        files[str(path)] = sha
    verify(files)
    verify(read(old.RUN/"sources.json"))
    docs = list(old.DOCS.glob("4[123]*md"))
    assert len(docs)==3
    locked = [*docs,seal,old.RUN/"sources.json",*RUN.glob("env/*"),Path(__file__)]
    save_once(RUN/"sources.json", {str(p):digest(p) for p in locked})
    print("6.4 sources verified",len(files),flush=True)


def gpu(valid=False):
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    return cd.Cache(old.RUN,torch.device("cuda"),load_valid=valid)


def calibrate():
    start = time.perf_counter()
    cache = gpu()
    loading = time.perf_counter()-start
    _, y, folds, rows, gamma = cd.group(cache,10,17)
    mask = folds!=0
    labels = torch.tensor(y[mask],device="cuda",dtype=torch.long)
    index = torch.tensor(rows[mask],device="cuda",dtype=torch.long)
    weight = cd.weights(y[mask],gamma[0],"cuda")
    stats = []
    for name in NAMES:
        for wd in (.01,.1):
            model = cd.network(name,y[mask],17,cache.device)
            opt = torch.optim.AdamW(model.parameters(),lr=5e-4,weight_decay=wd)
            for step in range(55):
                if step==5:
                    torch.cuda.synchronize()
                    torch.cuda.reset_peak_memory_stats()
                    start=time.perf_counter()
                pos=(torch.arange(32,device="cuda")+32*step)%len(labels)
                loss=cd.update(cache,model,opt,weight,labels,index,pos)
            torch.cuda.synchronize()
            seconds=time.perf_counter()-start
            assert loss.isfinite()
            start=time.perf_counter()
            with tempfile.TemporaryDirectory(dir=RUN) as tmp:
                for i in range(5):
                    p=Path(tmp)/f"{i}.pth"
                    torch.save(dict(state=model.state_dict(),probs=cd.predict(cache,model,rows[~mask])),p)
                    torch.load(p,weights_only=True,map_location="cpu")
                size=sum(f.stat().st_size for f in Path(tmp).iterdir())
            io=time.perf_counter()-start
            # Conservative upper bound using full-subset sizes even for inner folds.
            steps=(8+30)*3*100*(21 if wd==.01 else 6)
            row=dict(name=name,wd=wd,seconds50=seconds,ips=1600/seconds,
                     peak=torch.cuda.max_memory_allocated(),free=torch.cuda.mem_get_info()[0],
                     io5=io,size5=size,estimate=seconds*steps/50+io*6*(21 if wd==.01 else 6))
            stats.append(row)
            print(row,flush=True)
    estimate=sum(r["estimate"] for r in stats)+loading
    disk=shutil.disk_usage(RUN).free
    ok=estimate<43200 and min(r["free"] for r in stats)>2**30+600000000 and disk>810*max(r["size5"] for r in stats)*2
    save_once(RUN/"calibration.json",dict(loading=loading,stats=stats,estimate=estimate,disk=disk,ok=ok))
    assert ok
    print("estimated seconds",estimate)


if __name__=="__main__":
    environment()
    sources()
    calibrate()
