"""Check frozen artifacts, seal, and evaluate exactly once."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from datetime import datetime, timezone
import csv
import io
import hashlib
import numpy as np
from stage65_resume import RUN, OUT
from stage65_setup import (old, GROUPS, read, digest, environment, save_once, verify)
from stage65_eval import METHODS, evaluate
from stage65_verify import verify_results


def inventory():
    files=[p for p in RUN.rglob("*") if p.is_file() and p.suffix not in (".log",".tmp")
           and p.name not in ("sealed.json","unseal.json")]
    files.extend(Path("scripts").glob("stage65_*.py"))
    files.extend(OUT.glob("diagnostic_*.csv"))
    files.extend([OUT/"choices.csv",OUT/"reproduction.csv",OUT/"scope.json",OUT/"gamma.csv"])
    return {str(p):digest(p) for p in files}


def collect():
    verify(read(RUN/"sources.json"))
    verify(read(RUN/"train_lock.json"))
    verify(read(RUN/"cab_lock.json"))
    assert read(RUN/"gamma/summary.json")["searches"]==90
    assert read(OUT/"scope.json")["inherited_checkpoints"]==2160
    assert len(list((RUN/"fit").rglob("*.pth")))==4050
    assert len(list(OUT.glob("diagnostic_*.csv")))==4
    with (OUT/"reproduction.csv").open(encoding="utf-8-sig") as f:
        assert len(list(csv.DictReader(f)))==180
    values={}
    with np.load(old.FEATURES) as z:
        ids=z["image_ids"][2383:]
    for b,s in GROUPS:
        with np.load(RUN/"scores"/f"{b}_{s}.npz") as z:
            np.testing.assert_array_equal(z["ids"],ids)
            assert set(z.files)==set(METHODS)|{"ids"}
            values[b,s]={m:z[m] for m in METHODS}
            for p in values[b,s].values():
                assert p.shape==(421,5) and np.isfinite(p).all() and p.min()>=0
                np.testing.assert_allclose(p.sum(1),1,rtol=0,atol=1e-6)
    return ids,values


def guard(sealed,current,used):
    if sealed!=current or used:
        raise ValueError("Missing, altered or previously evaluated artifacts")


def main(cmd):
    environment()
    ids,values=collect()
    lock=RUN/"sealed.json"
    unlock=RUN/"unseal.json"
    if cmd=="seal":
        assert not unlock.exists() and not (OUT/"seeds.csv").exists()
        save_once(lock,inventory())
        print("sealed",digest(lock))
        return
    assert cmd=="evaluate"
    seal=read(lock)
    guard(seal,inventory(),unlock.exists())
    stamp=datetime.now(timezone.utc).isoformat()
    with unlock.open("x",encoding="utf-8") as f:
        import json
        json.dump(dict(utc=stamp,seal=digest(lock)),f)
    path=old.BASE/"stage1_venv/validation.csv"
    raw=path.read_bytes()
    assert hashlib.sha256(raw).hexdigest()==read(path.parent/"audit.json")["manifests"][path.name]["sha256"]
    data=list(csv.DictReader(io.StringIO(raw.decode("utf-8-sig"))))
    np.testing.assert_array_equal(ids,[row["image_id"] for row in data])
    y=np.array([int(row["grade"]) for row in data])
    checked={}
    def callback(**kwargs):
        checked.update(verify_results(**kwargs))
    print(evaluate(y,ids,values,OUT,verify_results=callback))
    assert checked["probabilities"]==120
    verify(seal)
    save_once(OUT/"integrity.json",dict(seal=digest(lock),utc=stamp,**checked))


if __name__=="__main__":
    main(sys.argv[1])
