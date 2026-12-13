"""Aggregate the registered comparisons from Stage 5.1. No test data."""
import csv
import json
import sys
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
assert ROOT==Path.cwd() and Path(sys.prefix).resolve()==ROOT/'.venv'
base=ROOT/'artifacts/aptos_lp'
out=base/'stage5_1/run01'
report=ROOT/'reports/aptos_linear_probe/stage5_1/run01'
assert report.resolve().is_relative_to(ROOT)
seeds=(17,42,2026)
models=('B2-P','B3','B4')
rates=('1e-4','5e-4','1e-3')
fixed=rates[0]
runs={}
for path in out.glob('B*/*/*/*/*/metrics.json'):
    r=json.loads(path.read_text())
    runs[r['model'],r['budget'],r['seed'],r['lr'],r['loss']]=r
assert sum(k[-1]=='ce' for k in runs)==54


def get(m,b,s,lr=fixed,kind='ce'):
    return runs[m,b,s,lr,kind]


def row(m,b,s,lr=fixed,epoch=100,kind='ce'):
    return get(m,b,s,lr,kind)['curve'][epoch-1]


def metrics(val):
    return np.array([val['accuracy'],val['macro_f1'],*val['recall']])


def values(m,b,lr=fixed,epoch=100,kind='ce'):
    return np.array([metrics(row(m,b,s,lr,epoch,kind)['val']) for s in seeds])


def passed(a,ref,full_exception=False):
    d=(a-ref).mean(0)
    clear=d[0]>=.01 or (full_exception and a[:,0].mean()>=351/421 and d[0]>0)
    return bool(clear and (a[:,0]>ref[:,0]).sum()>=2 and d[1]>=-.01 and a[:,2:].min()>0)


def save(name,header,records):
    with (report/name).open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(header.split())
        writer.writerows(records)


decisions={}
for b in (10,40):
    ref=values('B2-P',b)
    trigger=None
    evidence={}
    for m in ('B3','B4'):
        a=values(m,b)
        count=sum(get(m,b,s)['stop']=='platform' for s in seeds)
        grades=[g for g in (1,3,4) if a[:,g+2].min()==0 or (a-ref).mean(0)[g+2]<=-.05]
        if count>=2 and grades and not trigger:
            trigger=m
        evidence[m]=dict(platform=count,grades=grades)
    decisions[str(b)]=dict(trigger=trigger,evidence=evidence)
print(decisions)
path=out/'decisions.json'
if path.exists():
    assert json.loads(path.read_text())==decisions
else:
    path.write_text(json.dumps(decisions,indent=2))
if '--gate' in sys.argv:
    raise SystemExit()
assert len(runs)==54+18*sum(bool(d['trigger']) for d in decisions.values())
report.mkdir(parents=True,exist_ok=False)
detail,aggregates,pairs,curves,diagnosis,choices,variants=[],[],[],[],[],[],[]
names='accuracy macro_f1 recall0 recall1 recall2 recall3 recall4'
for b in (10,40):
    comparisons={}
    for m in ('B0','B2'):
        comparisons[m]=np.array([metrics(json.loads((base/'stage5/heads/run01'/m/str(b)/str(s)/'metrics.json').read_text())['selected']) for s in seeds])
        aggregates.append([b,m,'legacy','-',*comparisons[m].mean(0),'-','-'])
    for m in models:
        comparisons[m]=values(m,b)
        chosen=[]
        for s in seeds:
            candidates=[(row(m,b,s,lr,e)['val']['accuracy'],e,lr) for lr in rates for e in (25,50,75,100)]
            _,ep,lr=min(candidates,key=lambda v:(-v[0],v[1],float(v[2])))
            v=row(m,b,s,lr,ep)['val']
            chosen.append(metrics(v))
            choices.append([b,m,s,lr,ep,*metrics(v)])
        comparisons[m+'*']=np.array(chosen)
        for lr in rates:
            for e in (20,100):
                v=values(m,b,lr,e)
                aggregates.append([b,m,lr,e,*v.mean(0),sum(get(m,b,s,lr)['stop']=='platform' for s in seeds),
                                   np.mean([row(m,b,s,lr,e)['train']['accuracy'] for s in seeds])])
        aggregates.append([b,m,'search','-',*np.mean(chosen,0),'-','-'])
        early=[row(m,b,s,epoch=20) for s in seeds]
        late=[row(m,b,s) for s in seeds]
        better=sum(y['train']['accuracy']>x['train']['accuracy'] and y['val']['accuracy']>x['val']['accuracy'] for x,y in zip(early,late))
        over=sum(y['train']['loss']<x['train']['loss'] and y['val']['loss']>x['val']['loss'] and y['val']['accuracy']<x['val']['accuracy'] for x,y in zip(early,late))
        gain=(values(m,b)-values(m,b,epoch=20)).mean(0)[0]
        diagnosis.append([b,m,better,over,gain*100,better>=2 and gain>=.01,over>=2])
    def compare(label,m,ref,a,r):
        for i,s in enumerate(seeds):
            pairs.append([b,label,m,ref,s,*((a[i]-r[i])*100)])
        pairs.append([b,label,m,ref,'mean',*((a-r).mean(0)*100)])
        return passed(a,r,ref=='B0')
    for suffix,setting in [('','fixed'),('*','search')]:
        for m in models:
            a=comparisons[m+suffix]
            refs=['B0','B2' if m=='B2-P' else 'B2-P']
            if m=='B4':
                refs.append('B3')
            for ref in refs:
                r=comparisons[ref if ref in ('B0','B2') else ref+suffix]
                ok=compare(setting,m,ref,a,r)
                print(b,setting,m,ref,'delta_pp',np.round((a-r).mean(0)[:2]*100,3),'pass',ok)
    chosen=decisions[str(b)]['trigger']
    if chosen:
        for kind in ('weighted','focal','sampler'):
            matched=values('B2-P',b,kind=kind)
            for m in ('B2-P',chosen):
                a=values(m,b,kind=kind)
                same=values(m,b)
                ok=compare(kind,m,m+' CE',a,same)
                second=compare(kind,m,'B2-P '+kind,a,matched) if m==chosen else False
                goals=decisions[str(b)]['evidence'][chosen]['grades']
                improved=all((a-same).mean(0)[g+2]>0 for g in goals)
                variants.append([b,m,kind,*a.mean(0),ok,second,improved,ok and second and improved])
for key,r in sorted(runs.items()):
    for d in r['curve']:
        e=d['epoch']
        if e%5==0 or e==1:
            curves.append([*key,e,d['steps'],d['grad'],d['train']['loss'],d['val']['loss'],
                           d['train']['accuracy'],d['val']['accuracy'],d['train']['macro_f1'],d['val']['macro_f1']])
        if e in (20,25,50,75,100,len(r['curve'])):
            v=d['val']
            cm=np.array(v['confusion_matrix'])
            detail.append([*key,e,r['stop'],len(r['curve']),*metrics(v),*[cm[i,j] for i,j in ((1,2),(2,1),(3,2),(2,3),(4,2),(2,4))]])
save('summary.csv','budget model lr epoch '+names+' platforms train_accuracy',aggregates)
save('selection.csv','budget model seed lr epoch '+names,choices)
save('paired.csv','budget comparison model reference seed '+names.replace('accuracy','accuracy_pp').replace('macro_f1','macro_f1_pp').replace('recall','delta_pp_R'),pairs)
save('diagnosis.csv','budget model improved_seeds overfit_seeds delta_acc_pp insufficient20 overfit',diagnosis)
save('checkpoints.csv','model budget seed lr objective epoch stop stop_epoch '+names+' DR1to2 DR2to1 DR3to2 DR2to3 DR4to2 DR2to4',detail)
save('zero_recall.csv','model budget seed lr objective epoch zero_grades',
     [v[:6]+[','.join(str(i) for i,x in enumerate(v[10:15]) if x==0)]
      for v in detail if min(v[10:15])==0])
save('curves.csv','model budget seed lr objective epoch steps grad_max train_ce val_ce train_acc val_acc train_f1 val_f1',curves)
if variants:
    save('rescue.csv','budget model objective '+names+' beats_own_ce beats_matched improves_target passes',variants)
(report/'decisions.json').write_text(json.dumps(decisions,indent=2))
print('trajectories',len(runs),'seconds',sum(x['seconds'] for x in runs.values()))
