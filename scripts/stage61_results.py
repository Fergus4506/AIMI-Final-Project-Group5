"""Compare the locked stage 6.1 decisions with validation grades and historical anchors."""
from collections import Counter
from pathlib import Path
import sys, csv, json
import numpy as np
from stage61_run import ROOT, MODELS, GROUPS, BASE, RUN, S1, sha, read, verify
from run_aptos_lp_stage2 import score

OUT=ROOT/'reports/aptos_linear_probe/stage6_1/run01'
NAMES=['accuracy','macro_f1']+[f'recall{i}' for i in range(5)]


def write(name, rows):
    with (OUT/name).open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    assert ROOT==Path.cwd() and (ROOT/'.venv').resolve()==Path(sys.prefix).resolve()
    verify('sealed.json')
    verify('locked.json')
    v=S1/'validation.csv'
    assert sha(v)==read(S1/'audit.json')['manifests'][v.name]['sha256']
    with v.open(encoding='utf-8-sig') as f:
        rows=list(csv.DictReader(f))
    truth=np.array([int(r['grade']) for r in rows])
    ids=[r['image_id'] for r in rows]
    assert np.bincount(truth).tolist()==[216,40,111,21,33]
    with (RUN/'audit_metrics.csv').open() as f:
        audit={(int(r['budget']),int(r['seed']),r['method']):r for r in csv.DictReader(f)}
    ablation=[]
    detail,summary,changes,cm,rule_rows,paired,gates,reasons=[],[],[],[],[],[],[],[]
    results={10:{},40:{}}
    for b,s in GROUPS:
        p=RUN/str(b)/str(s)
        with np.load(p/'pred.npz') as z:
            pred=dict(z)
        with np.load(p/'data.npz') as z:
            assert z['ids'][-421:].tolist()==ids
        rules=read(p/'rules.json')
        for k,t in rules.items():
            for pair,r in t.items():
                rule_rows.append(dict(budget=b,seed=s,method=k,pair=pair,**r))
            with np.load(p/f'{k}_reasons.npz') as z:
                counts=Counter(z['reason'].tolist())
            reasons.append(dict(budget=b,seed=s,method=k,**{m:counts[m] for m in
                ('wide_gap','no_support','rare_confusion','sparse','nonpositive','switch')}))
            assert counts['switch']==(pred[k]!=pred['C0']).sum()
        meta=read(MODELS/str(b)/str(s)/'base/final.json')
        c=meta['models']['C0']['validation']['best_C']
        for k in ('A0','A1'):
            prefix=BASE/f'stage6/run01/eval/main/{k}_{b}_{s}_'
            with np.load(str(prefix)+'predictions.npz') as z:
                assert z['image_ids'].tolist()==ids and np.array_equal(truth,z['truth'])
                pred[k]=z['pred']
            if k=='A1' and c==read(Path(str(prefix)+'metrics.json'))['selected']['C']:
                assert np.array_equal(pred[k],pred['C0'])
        base=pred['C0']
        for prev,k in [('C4','C5'),('C5','C6')]:
            blocked=(pred[prev]!=base)&(pred[k]==base)
            assert ((pred[k]==base)|(pred[k]==pred[prev])).all()
            ablation.append(dict(budget=b,seed=s,step=f'{prev}>{k}',blocked=int(blocked.sum()),
                lost_saves=int((blocked & (pred[prev]==truth)).sum()),
                prevented_harm=int((blocked & (base==truth)).sum())))
        for k,q in pred.items():
            change=q!=base
            saved=int((change & (q==truth)).sum())
            harmed=int((change & (base==truth)).sum())
            wrong=int(change.sum())-saved-harmed
            assert int((q==truth).sum()-(base==truth).sum())==saved-harmed
            stats=score(truth,q)
            a=np.array([stats['accuracy'],stats['macro_f1'],*stats['recall']])
            if k not in ('A0','A1'):
                row=audit[b,s,k]
                np.testing.assert_allclose(a,[float(row[n]) for n in NAMES],rtol=0,atol=1e-6)
                assert [saved,harmed,wrong]==[int(row[n]) for n in ('saved','harmed','wrong_to_wrong')]
            results[b].setdefault(k,[]).append(a)
            tags=dict(budget=b,seed=s,method=k)
            detail.append(dict(**tags,**dict(zip(NAMES,a)),C0_C=c,hits=int((q==truth).sum()),
                               DR3_hits=stats['correct'][3],zero=','.join(str(i) for i,r in enumerate(a[2:]) if r==0),
                               changed=int(change.sum()),rate=change.mean(),saved=saved,harmed=harmed,wrong_to_wrong=wrong,
                               saved_fraction=saved/change.sum() if change.any() else 'NA'))
            for i in range(5):
                cm.append(dict(**tags,truth=i,**{f'pred{j}':v for j,v in enumerate(stats['confusion_matrix'][i])}))
                for j in range(5):
                    if i==j:
                        continue
                    t=truth[(base==i)&(q==j)]
                    changes.append(dict(**tags,source=i,target=j,saved=int((t==j).sum()),harmed=int((t==i).sum()),
                                        wrong_to_wrong=int(((t!=i)&(t!=j)).sum())))
    for b,by in results.items():
        for name,x in by.items():
            a=np.array(x)
            assert a.shape==(3,7)
            summary.append(dict(budget=b,method=name,**dict(zip(NAMES,a.mean(0))),
                                gap_pp=100*(351/421-a[:,0].mean()),matched=a[:,0].mean()>=351/421))
            print(b,name,np.round(100*a.mean(0),3))
            for ref,y in by.items():
                if ref==name:
                    continue
                d=(a-np.array(y))*100
                for seed,row in zip((17,42,2026),d):
                    paired.append(dict(budget=b,method=name,reference=ref,seed=seed,**dict(zip(NAMES,row))))
                avg=d.mean(0)
                wins=int((d[:,0]>0).sum())
                zero=bool((a[:,2:]==0).any())
                ok=not zero and wins>=2 and avg[1]>=-1 and (avg[0]>=1 or
                    (ref=='A0' and a[:,0].mean()>=351/421 and avg[0]>0))
                gates.append(dict(budget=b,method=name,reference=ref,acc_pp=avg[0],f1_pp=avg[1],
                                  wins=wins,zero=zero,stable=bool(ok)))
    assert OUT.resolve().is_relative_to(ROOT)
    OUT.mkdir(parents=True)
    for name,records in [('ablation',ablation),('summary',summary),('seeds',detail),('corrections',changes),('confusion',cm),
                         ('rules',rule_rows),('paired_pp',paired),('gates',gates),('reasons',reasons)]:
        write(name+'.csv',records)
    (OUT/'trigger.json').write_text(json.dumps(read(RUN/'gate.json'),indent=2))
    (OUT/'integrity.json').write_text(json.dumps({k:sha(RUN/k) for k in
        ('tiles/features.npz','locked.json','sealed.json','audit_metrics.csv')},indent=2))
    print('Verified all validation metrics against the independent audit.')


if __name__=='__main__':
    main()
