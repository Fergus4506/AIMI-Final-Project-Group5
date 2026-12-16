"""Reduce 7.1 batch measurements, preserving unstable rounds and matched reruns."""
import csv
import json
import sys
from pathlib import Path


import numpy as np

BASE=Path('artifacts/aptos_lp/stage7_1/run01/gpu')
OUT=Path('reports/aptos_linear_probe/stage7_1/run01')
ROUTES=('cached','gpu','e2e')


def read(p):
    return json.loads(p.read_text(encoding='utf-8-sig'))


def table(p,rows):
    with p.open('w',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def groups():
    for seed in (17,42,2026):
        for b in ((1,8,16,32) if seed==17 else (1,8)):
            for route in ROUTES:
                for m in (range(9) if seed==17 else (0,4,6,7,8)):
                    yield f'M{m}',seed,b,route


def reduce_group(phase,key):
    model,seed,b,route=key
    identity=dict(model=model,seed=seed,batch=b,route=route)
    rows=[]
    for i in range(5):
        p=BASE/f'{phase}_{model}_{seed}_{i}_{b}_{route}.json'
        v=read(p)
        assert v['round']==i and v['warm']==30 and all(v[k]==x for k,x in identity.items())
        times=np.asarray(v['times'])
        assert times.shape==(200,) and np.isfinite(times).all() and (times>0).all()
        assert v['min_free']>=2**30 and v['reserved']>=v['peak_bytes']>=v['resident']>0
        rows.append(dict(**identity,phase=phase,round=i,p50_ms=np.median(times),
                    p95_ms=np.percentile(times,95),ips=b*200000/times.sum(),
                    amortized_ms=times.mean()/b,peak_bytes=v['peak_bytes'],reserved_bytes=v['reserved'],
                    resident_bytes=v['resident'],min_free_bytes=v['min_free'],load_seconds=v['load']))
    result=dict(**identity,phase=phase)
    for k in ('p50_ms','p95_ms','ips','amortized_ms','load_seconds'):
        vals=np.array([row[k] for row in rows])
        result[k]=np.median(vals)
        result[k+'_min']=vals.min()
        result[k+'_max']=vals.max()
        result[k+'_sd']=vals.std(ddof=1)
        result[k+'_cv']=vals.std(ddof=1)/vals.mean()
    for k in ('peak_bytes','reserved_bytes','resident_bytes','min_free_bytes'):
        result[k]=(min if k=='min_free_bytes' else max)(row[k] for row in rows)
    result['unstable']=int(result['p50_ms_cv']>.10)
    return rows,result


def flags(rows):
    return sorted({f"{r['seed']}_{r['batch']}_{r['route']}" for r in rows if r['unstable']})


def main():
    first={k:reduce_group('formal',k) for k in groups()}
    assert len(first)==168
    baseline=[x[1] for x in first.values()]
    table(BASE/'formal_summary.csv',baseline)
    retry=flags(baseline)
    f=BASE/'retry.json'
    if not f.exists():
        f.write_text(json.dumps(retry))
    assert read(f)==retry
    print('Retry groups',retry,flush=True)
    if 'screen' in sys.argv:
        return
    rounds,summary=[],[]
    for key,(rr,result) in first.items():
        m,s,b,route=key
        if f'{s}_{b}_{route}' in retry:
            rr,result=reduce_group('retry',key)
        rounds.extend(rr)
        summary.append(result)
    assert len(rounds)==840
    index={(r['model'],r['seed'],r['batch'],r['route']):r for r in summary}
    # If seed checks change the category, the reference or affected candidate is flagged.
    def grade(ratio):
        return 0 if ratio<=1.1 else 1 if ratio<=1.2 else 2
    conflicts=[]
    for batch in (1,8):
        for m in (f'M{i}' for i in range(9)):
            matches=[index[m,s,batch,'e2e'] for s in ((17,42,2026) if m in ('M0','M4','M6','M7','M8') else (17,))]
            for field in (('p50_ms','p95_ms','peak_bytes') if batch==1 else ('peak_bytes',)):
                ratios=[x[field]/index['M0',x['seed'],batch,'e2e'][field] for x in matches]
                old=[first[m,x['seed'],batch,'e2e'][1][field]/first['M0',x['seed'],batch,'e2e'][1][field] for x in matches]
                if len(set(map(grade,ratios+old)))>1 or any(x['p50_ms_cv']>.10 for x in matches):
                    conflicts.append(dict(model=m,batch=batch,metric=field,ratios=ratios))
                    matches[0]['unstable']=1
    (BASE/'conflicts.json').write_text(json.dumps(conflicts,indent=2))
    table(OUT/'inference.csv',summary)
    table(OUT/'inference_rounds.csv',rounds)
    print('Groups, rounds, unstable, seed conflicts',len(summary),len(rounds),
          sum(x['unstable'] for x in summary),len(conflicts))


if __name__=='__main__':
    main()
