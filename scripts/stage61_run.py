"""Fit only on training subsets. Seal rules before full refits, then seal predictions."""
from pathlib import Path
import csv, hashlib, json, sys, time
import numpy as np
from stage61_fit import fit_group, stratified
from stage61_rules import apply, learn, tests

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT/'artifacts/aptos_lp'
RUN = BASE/'stage6_1/run01'
MODELS = ROOT/'models/stage6_1/run01'
S1 = BASE/'stage1_venv'
SEEDS = (17,42,2026)
GROUPS = [(b,s) for b in (10,40) for s in SEEDS]


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def save(p,x):
    with p.open('x') as f:
        json.dump(x,f,indent=2,allow_nan=False)


def read(p):
    return json.loads(p.read_text(encoding='utf-8-sig'))


def inputs():
    g = BASE/'stage6/run01/A1/features.npz'
    l = RUN/'tiles/features.npz'
    assert sha(g)=='2296d609116fdd9f4a42d36ac2c8039789f684b820d1a4bc535ddedaba948e49'
    assert sha(l)==read(l.parent/'summary.json')['sha256']
    with np.load(g) as a, np.load(l) as z:
        ids=a['image_ids']
        assert np.array_equal(ids,z['image_ids']) and len(set(ids))==2804
        return ids,a['features'],z['features']


def group(arrays,b,s):
    ids,g,l=arrays
    path=S1/f'seed{s}_{b}pct.csv'
    assert sha(path)==read(S1/'audit.json')['manifests'][path.name]['sha256']
    with path.open(encoding='utf-8-sig') as f:
        rows=list(csv.DictReader(f))
    pos={key:i for i,key in enumerate(ids[:2383])}
    ix=[pos[r['image_id']] for r in rows]+list(range(2383,2804))
    y=np.array([int(r['grade']) for r in rows],dtype=np.int64)
    assert len(set(ix))==len(ix)==len(y)+421 and len(y)=={10:238,40:953}[b]
    return ids[ix],g[ix],l[ix],y,stratified(y,s,5)


def check_order(m,other,final):
    def orders(info,key):
        model=info['models'][key]
        return [r['order_hashes'] for r in ([model['validation']] if final else model['folds'])]
    a=orders(m,'C2')
    assert a==orders(m,'C2-G') and all(len(q)==100 for q in a)
    if other:
        assert a==orders(other,'C7')


def fit(inputs,b,s,attention=False,final=False):
    ids,g,l,y,folds=inputs
    p=MODELS/str(b)/str(s)/('attention' if attention else 'base')
    if not final:
        p.mkdir(parents=True)
    t=time.perf_counter()
    scores=fit_group(g,l,y,folds,s,p,attention=attention,final=final)
    print(b,s,'extra' if attention else 'base','final' if final else 'oof',round(time.perf_counter()-t,2),flush=True)
    for a in scores.values():
        assert a.shape==(421 if final else len(y),5)
        assert a.min()>=0 and np.max(np.abs(a.sum(1)-1))<=1e-6
    meta='final.json' if final else 'metadata.json'
    check_order(read(p.parent/'base'/meta),read(p/meta) if attention else None,final)
    return scores


def freeze(paths,name):
    save(RUN/name,{str(p.relative_to(ROOT)):sha(p) for p in sorted(paths)})


def verify(name):
    assert all(sha(ROOT/k)==v for k,v in read(RUN/name).items())


def main():
    tests()
    assert ROOT==Path.cwd() and Path(sys.prefix).resolve()==ROOT/'.venv'
    assert MODELS.resolve().is_relative_to(ROOT) and RUN.resolve().is_relative_to(ROOT)
    arrays=inputs()
    args=sys.argv[1:]
    if args==['oof']:
        for b,s in GROUPS:
            p=RUN/str(b)/str(s)
            p.mkdir(parents=True)
            inputs_=group(arrays,b,s)
            ids,_,_,y,folds=inputs_
            scores=fit(inputs_,b,s)
            np.savez(p/'base.npz',ids=ids,y=y,folds=folds,**scores)
            save(p/'fold_hashes.json',[dict(train=hashlib.sha256(ids[:len(y)][folds!=k].tobytes()).hexdigest(),
                       held=hashlib.sha256(ids[:len(y)][folds==k].tobytes()).hexdigest()) for k in range(5)])
        gate={}
        for b in (10,40):
            counts=[]
            for s in SEEDS:
                p=RUN/str(b)/str(s)
                with np.load(p/'base.npz') as a:
                    table=learn(a['C0'],a['C2'],a['y'])
                counts.append(sum(r['allow'] and r['S']>0 and r['H']>0 for r in table.values()))
            gate[str(b)]=dict(counts=counts,trigger=sum(n>0 for n in counts)>=2)
        save(RUN/'gate.json',gate)
        print(gate,flush=True)
        for b,s in GROUPS:
            p=RUN/str(b)/str(s)
            with np.load(p/'base.npz') as f:
                a=dict(f)
            rules={k:learn(a['C0'],a[aux],a['y']) for k,aux in [('C6','C2'),('C6-G','C2-G')]}
            if gate[str(b)]['trigger']:
                scores=fit(group(arrays,b,s),b,s,True)
                np.savez(p/'attention.npz',**scores)
                rules['C7']=learn(a['C0'],scores['C7'],a['y'])
            save(p/'rules.json',rules)
        paths=[RUN/'gate.json',RUN/'tiles/summary.json',*MODELS.rglob('metadata.json'),
               *RUN.glob('*/*/rules.json'),*RUN.glob('*/*/fold_hashes.json'),
               *RUN.glob('[14]0/*/*.npz'),*[ROOT/'scripts'/f'stage61_{k}.py' for k in ('rules','fit','run','tiles')]]
        freeze(paths,'locked.json')
        print('RULES LOCKED')
    elif args==['final']:
        verify('locked.json')
        for b,s in GROUPS:
            p=RUN/str(b)/str(s)
            rules=read(p/'rules.json')
            inputs_=group(arrays,b,s)
            with np.load(p/'base.npz') as f:
                a=dict(f)
            for k,v in zip(('ids','y','folds'),(inputs_[0],inputs_[3],inputs_[4])):
                assert np.array_equal(a[k],v)
            scores=fit(inputs_,b,s,final=True)
            if 'C7' in rules:
                scores.update(fit(inputs_,b,s,True,True))
                with np.load(p/'attention.npz') as f:
                    a.update(f)
            for k,x in scores.items():
                a[k]=np.concatenate((a[k],x))
            np.savez(p/'data.npz',**a)
            pred={k:v.argmax(1) for k,v in scores.items()}
            pred['C3']=((scores['C0']+scores['C2'])/2).argmax(1)
            for k,table in rules.items():
                aux={'C6':'C2','C6-G':'C2-G','C7':'C7'}[k]
                c4,c5,c6,details=apply(scores['C0'],scores[aux],table)
                if k=='C6':
                    pred.update(C4=c4,C5=c5)
                pred[k]=c6
                np.savez(p/f'{k}_reasons.npz',**details)
            np.savez(p/'pred.npz',**pred)
        verify('locked.json')
        freeze([RUN/'locked.json',*RUN.glob('[14]0/*/*.npz'),*MODELS.rglob('final.json')],'sealed.json')
        print('PREDICTIONS SEALED')
    else:
        raise SystemExit('Choose oof or final')


if __name__=='__main__':
    main()
