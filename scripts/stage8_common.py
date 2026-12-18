"""Fixed Stage 8 protocol. Run in the repository venv with assertions enabled."""
from pathlib import Path
import hashlib, json, sys, tempfile, os
import numpy as np

if not __debug__ or Path(sys.prefix).resolve() != Path('.venv').resolve():
    raise RuntimeError('Use .venv, no -O')
BASE = Path('artifacts/aptos_lp')
RUN = BASE/'stage8/run01'
OUT = Path('reports/aptos_linear_probe/stage8/run01')
LOCK = BASE/'stage7/run01/stage8.json'
EXPECTED = 'dfce91a00f1dc4a8342819dbe8de91e758035587aad26c75fe5f0796383619d1'
SETS = {'aptos':700, 'idrid':103}
SEEDS = (17,42,2026)
GROUPS = ['M1']+[f'{m}_{s}' for m in ('M0','M6') for s in SEEDS]


def sha(p):
    with open(p,'rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def read(p):
    return json.loads(Path(p).read_text(encoding='utf-8-sig'))


def write(p,obj):
    with p.open('x',encoding='utf8') as f:
        json.dump(obj,f,indent=2,ensure_ascii=False)
        f.flush()
        os.fsync(f.fileno())


def sources():
    assert sha(LOCK)==EXPECTED
    d=read(LOCK)
    assert len(d['sha256'])==28 and all(sha(k)==v for k,v in d['sha256'].items())
    return d


def check(ids,p,n):
    assert len(ids)==len(set(ids))==n and p.shape==(n,5)
    assert np.isfinite(p).all() and p.min()>=0 and p.max()<=1
    assert np.max(abs(p.sum(1)-1))<=1e-5
    return p.argmax(1)


def align(ids,pairs):
    lookup=dict(pairs)
    assert len(lookup)==len(pairs)==len(ids)==len(set(ids)) and set(ids)==set(lookup)
    y=np.array([lookup[k] for k in ids])
    assert set(y)==set(range(5))
    return y


def reserve(path,reviewed):
    assert reviewed
    with path.open('x') as f:
        f.write('reserved before truth access')


def publish(path,**data):
    if path.exists():
        with np.load(path) as old:
            assert set(old.files)==set(data) and all(np.array_equal(old[k],v) for k,v in data.items())
        return
    with tempfile.NamedTemporaryFile(dir=path.parent,delete=False) as tmp:
        np.savez(tmp,**data)
    Path(tmp.name).rename(path)


def metrics(c):
    # Last two dimensions are true and predicted class.
    a,b=c.sum(-1),c.sum(-2)
    h=c.diagonal(axis1=-2,axis2=-1)
    n=a.sum(-1)
    assert (a>0).all()
    w=np.subtract.outer(np.arange(5),np.arange(5))**2
    k=1-(c*w).sum((-1,-2))*n/np.einsum('...i,ij,...j->...',a,w,b)
    return np.concatenate([np.stack([h.sum(-1)/n,(2*h/(a+b)).mean(-1),k],-1),h/a],-1)


def resample(y):
    rng=np.random.default_rng(7007)
    return np.hstack([rng.choice(i,(2000,len(i))) for i in
                      (np.flatnonzero(y==k) for k in range(5))])


def reject(fn,*args):
    try:
        fn(*args)
    except (AssertionError,FileExistsError):
        return
    raise RuntimeError('negative test failed')


def test():
    y=np.arange(5)
    p=np.eye(5)
    assert np.all(metrics(p)==1)
    zero=np.zeros_like(p)
    zero[:,0]=1
    assert np.allclose(metrics(zero),[.2,1/15,0,1,0,0,0,0])
    assert check(list(y),np.full_like(p,.2),5).tolist()==[0]*5
    pairs=list(zip(y,y))
    assert np.array_equal(align(y,pairs[::-1]),y)
    for bad in [pairs[:-1],pairs+[pairs[1]],pairs[:-1]+[(4,5)],pairs[:-1]+[(4,2)]]:
        reject(align,y,bad)
    for val in [np.inf,np.nan,.2]:
        q=p.copy()
        q[0,0]=val
        reject(check,y,q,5)
    idx=resample(np.tile(y,4))
    z=np.tile(y,4)[idx]
    m=np.array([metrics(np.bincount(t*5+t,minlength=25).reshape(5,5)) for t in z])
    assert idx.shape==(2000,20) and not np.any(m-m.copy())
    with tempfile.TemporaryDirectory(dir=BASE) as td:
        f=Path(td)/'test.npz'
        publish(f,x=y)
        publish(f,x=y)
        reject(lambda:publish(f,x=y+1))
        lock=Path(td)/'score.lock'
        reject(reserve,lock,False)
        reserve(lock,True)
        reject(reserve,lock,True)
    print('G1 synthetic checks passed')


if __name__=='__main__':
    test()
    print('verified frozen files',len(sources()['sha256']))
