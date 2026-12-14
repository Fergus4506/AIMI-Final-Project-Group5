"""Resume unaffected groups after the C-CAB repeatability stop in run01."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import stage65_setup as setup
import stage65_gamma as gs
from stage65_setup import old,save_once,digest,verify,read
RUN=setup.RUN=setup.RUN.with_name("run02")
OUT=setup.OUT=setup.OUT.with_name("run02")
gs.RUN=RUN/"gamma"
import stage65_train as t


def unaffected():
    setup.environment()
    OUT.mkdir(exist_ok=True,parents=True)
    verify(read(RUN/"sources.json"))
    verify(read(RUN.with_name("run01")/"train_lock.json"))
    assert not (RUN/"sealed.json").exists()
    paths=[Path("scripts")/f"stage65_{n}.py" for n in ("train","fit","resume","gamma")]
    save_once(RUN/"train_lock.json",{str(p):digest(p) for p in paths})
    cache=setup.gpu(True)
    for b,s in setup.GROUPS:
        for name in setup.NAMES:
            if b==40 and name!="C-CAB" and not (s==17 and name=="C-Match"):
                t.train(cache,b,s,name)
    verify(read(RUN/"train_lock.json"))


if __name__=="__main__":
    unaffected()
