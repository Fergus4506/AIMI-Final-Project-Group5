"""Lock unlabeled predictions, then evaluate once with a second count-based audit."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import csv
from datetime import datetime,timezone
import hashlib
import io
import json
import tempfile
from time import perf_counter
import numpy as np
from stage66_inputs import RUN,OUT,KEYS,PRIOR_REPORT,old,cd,environment,read,digest,save_once,verify,paths
from stage66_oof import guard,independent
from stage66_eval import evaluate
from stage66_history import history,read_rows

METHODS=("T0","T1","T2","T3","T4","T5","T6","T7","T2c","T5c")
LOCK=RUN/"sealed.json"
USED=RUN/"unseal.json"


def check(y,values,out):
    def rows(name,n):
        rows=read_rows(out/f"val_{name}.csv")
        assert len(rows)==n
        return rows
    def key(r):
        return int(r["budget"]),int(r["seed"]),r["head"]
    def same(row,**fields):
        for k,v in fields.items():
            if isinstance(v,(bool,np.bool_)):
                assert row[k]==str(v),(k,row[k],v)
            else:
                assert abs(float(row[k])-v)<1e-10,(k,row[k],v)
    scores={}
    for row in rows("metrics",120):
        k=key(row)
        m=row["method"]
        p=values[k][m]
        a=p.argmax(1)
        cm=np.zeros((5,5),int)
        for i,j in zip(y,a):
            cm[i,j]+=1
        f=[]
        for j in range(5):
            n=cm[j].sum()
            d=cm[:,j].sum()
            hit=cm[j,j]
            f.append(2*hit/(n+d))
            same(row,**{f"hits{j}":hit,f"support{j}":n,f"predicted{j}":d,
                        f"precision{j}":hit/max(d,1),f"recall{j}":hit/n})
        ce=-sum(np.log(max(float(v[j]),1e-12)) for v,j in zip(p,y))/421
        same(row,accuracy=(a==y).mean(),hits=cm.trace(),macro_f1=sum(f)/5,ce=ce)
        scores[k,m]=a,cm,sum(f)/5
    assert len(scores)==120
    for r in rows("confusion",600):
        cm=scores[key(r),r["method"]][1]
        same(r,**{f"pred{i}":v for i,v in enumerate(cm[int(r["truth"])])})
    for r in rows("dr2_confusion",120):
        cm=scores[key(r),r["method"]][1]
        same(r,**{f"DR{i}_to_DR{j}":cm[i,j] for i in range(5) for j in range(5) if (i==2)!=(j==2)})
    groups={}
    for r in rows("paired",96):
        k=key(r)
        a,ca,fa=scores[k,r["candidate"]]
        b,cb,fb=scores[k,r["reference"]]
        saved=((a==y)&(b!=y)).sum()
        harmed=((a!=y)&(b==y)).sum()
        delta=saved-harmed
        assert delta==ca.trace()-cb.trace()
        same(r,saved=saved,harmed=harmed,disagreements=(a!=b).sum(),delta_hits=delta,
             delta_hits3=ca[3,3]-cb[3,3],delta_macro_f1=fa-fb,delta_accuracy=delta/421)
        groups.setdefault((k[0],k[2],r["reference"]),[]).append(
            (delta,fa-fb,ca.diagonal().min(),ca[3,3]-cb[3,3]))
    stable={}
    for r in rows("gates",32):
        b,h,ref=int(r["budget"]),r["head"],r["reference"]
        g=groups[b,h,ref]
        assert len(g)==3
        net,f,pos,dr=np.array(g).T
        win=net.sum()>=13 and (net>0).sum()>=2 and f.mean()>=-.01 and pos.min()>0
        same(r,delta_hits=net.sum(),wins=(net>0).sum(),delta_hits3=dr.sum(),
             delta_macro_f1=f.mean(),stable_win=win)
        stable[b,h,ref]=win,net.sum(),dr.sum()
    assert len(stable)==32
    for r in rows("decisions",4):
        b,h=int(r["budget"]),r["head"]
        t=[scores[k,"T5"] for k in KEYS if k[0]==b and k[2]==h]
        hit=sum(m.trace() for _,m,_ in t)
        dr=sum(m[3,3] for _,m,_ in t)
        f=sum(v for _,_,v in t)/3
        same(r,hits=hit,hits3=dr,macro_f1=f,accuracy=hit/1263,recall3=dr/63,
             accuracy_target_met=hit>=(1026 if b==10 else 1053),
             macro_f1_target_met=f>=(.60 if b==10 else .67),dr3_target_met=dr>=(19 if b==10 else 29),
             scale_sensitive=stable[b,h,"T2"][1]>0 and stable[b,h,"T2c"][1]<=0)
        if (b,h)==(10,"C-Match"):
            win={i for i in range(8) if i!=5 and stable[b,h,f"T{i}"][0]}
            passes={0,1,2}<=win and stable[b,h,"T0"][2]>=0
            same(r,primary_effective=passes,class_contribution=passes and {3,6,7}<=win,
                 shrinkage_benefit=passes and 4 in win)
    assert len(history(out))==16


def inventory():
    files=[p for p in RUN.rglob("*") if p.is_file() and p not in (LOCK,USED)]
    files.extend(Path("scripts").glob("stage6[3456]_*.py"))
    files.extend(PRIOR_REPORT/name for name in ("summary.csv","historical_full.csv"))
    files.extend(p for p in OUT.iterdir() if p.name!="integrity.json" and not p.name.startswith("val_"))
    files.extend(old.DOCS.glob("4[678]*md"))
    return {str(p):digest(p) for p in files}


def collect():
    for name in ("locked","blind_lock"):
        verify(read(RUN/f"{name}.json"))
    for name in ("prepared","g2","blind"):
        verify(read(RUN/f"{name}.json")["files"])
    assert read(RUN/"g2.json")["proceed"]
    with np.load(cd.FEATURES) as z:
        ids=z["image_ids"][2383:]
    params=read(RUN/"final_params.json")
    values={}
    for key in KEYS:
        b,s,h=key
        with np.load(RUN/"blind"/f"{b}_{s}_{h}.npz") as z, np.load(paths(*key)[1]/"train.npz") as a:
            np.testing.assert_array_equal(ids,z["ids"])
            assert set(z.files)==set(METHODS)|{"ids","raw"}
            values[key]={m:z[m] for m in METHODS}
            assert z["raw"].shape==(421,5,5)
            independent(a["pooled"].astype(float),a["y"],int(a["epoch"]),z["raw"],params[str(key)],values[key])
    return ids,values


def main(command):
    start=perf_counter()
    environment()
    if command=="test":
        rng=np.random.default_rng(17)
        y=np.repeat(np.arange(5),[216,40,111,21,33])
        values={k:{m:rng.dirichlet(np.ones(5),421) for m in METHODS} for k in KEYS}
        with tempfile.TemporaryDirectory(dir=RUN.parent) as tmp:
            evaluate(y,values,Path(tmp))
            check(y,values,Path(tmp))
        print("synthetic audit passed")
        return
    assert not USED.exists() and not list(OUT.glob("val_*"))
    ids,values=collect()
    current=inventory()
    if command=="seal":
        save_once(LOCK,current)
        print(digest(LOCK),perf_counter()-start)
        return
    assert command=="evaluate"
    seal=read(LOCK)
    expected=np.load(old.RUN/"tokens/valid_ids.npy",allow_pickle=False)
    guard(seal,current,USED.exists(),ids,expected,
          sum(map(len,values.values())))
    stamp=datetime.now(timezone.utc).isoformat()
    with USED.open("x",encoding="utf-8") as f:
        json.dump(dict(utc=stamp,seal=digest(LOCK)),f)
    path=old.BASE/"stage1_venv/validation.csv"
    raw=path.read_bytes()
    assert hashlib.sha256(raw).hexdigest()==read(path.parent/"audit.json")["manifests"][path.name]["sha256"]
    data=list(csv.DictReader(io.StringIO(raw.decode("utf-8-sig"))))
    np.testing.assert_array_equal(ids,[row["image_id"] for row in data])
    y=np.array([int(row["grade"]) for row in data])
    evaluate(y,values,OUT)
    check(y,values,OUT)
    assert seal==inventory()
    save_once(OUT/"integrity.json",dict(seal=digest(LOCK),utc=stamp,probabilities=120,
              paired=96,gates=32,independent=True,seconds=perf_counter()-start,
              results={p.name:digest(p) for p in OUT.glob("val_*")}))
    print("Independent audit passed",stamp)


if __name__=="__main__":
    main(sys.argv[1])
