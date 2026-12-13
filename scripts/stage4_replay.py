"""Reproduce Stage 4 CPU linear-probe baselines using approved cached features."""
import argparse
import csv
import json
from pathlib import Path
import platform
import sys
from time import perf_counter

import numpy as np
from prepare_aptos_lp_stage1 import read_csv, read_json, require, sha256
from run_aptos_lp_stage2 import fit, softmax, score


def split(path, audit, filename, cache):
    rows = read_csv(path / filename)
    require(sha256(path / filename) == audit["manifests"][filename]["sha256"], f"Manifest hash mismatch: {filename}")
    ids = [row["image_id"] for row in rows]
    labels = np.asarray([int(row["grade"]) for row in rows])
    pos = {key: i for i, key in enumerate(cache[0])}
    require(all(key in pos for key in ids), f"Feature missing for {filename}")
    x = cache[1][[pos[key] for key in ids]].astype(np.float64)
    return (ids, np.column_stack((x, np.ones(len(ids)))), labels)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--stage1', type=Path, default=Path('artifacts/aptos_lp/stage1_venv'))
    ap.add_argument('--pilot', type=Path, default=Path('artifacts/aptos_lp/pilot_import'))
    ap.add_argument('--output', type=Path, default=Path('artifacts/aptos_lp/stage4/baseline/run01'))
    a=ap.parse_args()
    root = Path(__file__).resolve().parents[1]
    require(Path.cwd() == root and Path(sys.prefix).resolve() == root/'.venv'
            and sys.prefix != sys.base_prefix, 'Must run with project .venv')
    for path in (a.stage1, a.pilot, a.output):
        require(path.resolve().is_relative_to(root), 'Path outside repo')
    require(not a.output.exists(), f'Output exists: {a.output}')
    audit=read_json(a.stage1/'audit.json')
    ref=a.pilot/'stage4'/'aptos_reference.npz'
    expected=next((h for name,h in audit['inputs_sha256'].items() if Path(name).name==ref.name),None)
    require(expected is not None and sha256(ref)==expected, 'Reference cache hash differs from stage1 audit')
    stage3=a.pilot/'stage3'; stage3_audit=read_json(stage3/'audit.json')
    stage3_audit_hash=next((h for name,h in audit['inputs_sha256'].items() if Path(name).name=='audit.json' and 'stage3' in name),None)
    require(stage3_audit_hash is not None and sha256(stage3/'audit.json')==stage3_audit_hash, 'Stage 3 audit hash differs from stage1 provenance')
    ref_manifest=stage3/'aptos_reference.csv'
    require(sha256(ref_manifest)==stage3_audit['manifests']['aptos_reference']['sha256']==next(h for name,h in audit['inputs_sha256'].items() if Path(name).name=='aptos_reference.csv'), 'Stage 3 reference manifest hash mismatch')
    reference_rows=read_csv(ref_manifest)
    with np.load(ref, allow_pickle=False) as z:
        ids=z['image_ids'].tolist(); features=z['features']
    require(ids==[row['image_id'] for row in reference_rows], 'Reference feature IDs differ from stage3 manifest order')
    require(features.shape==(2804,384) and np.isfinite(features).all(), 'Invalid reference feature matrix')
    val=split(a.stage1,audit,'validation.csv',(ids,features))
    cs=audit['protocol']['linear_head']['C_candidates']
    candidates={}
    started=perf_counter()
    manifests=sorted(n for n in audit['manifests'] if n.startswith('seed'))
    manifests += ['train.csv']
    for filename in manifests:
        tr=split(a.stage1,audit,filename,(ids,features))
        rows=[]
        for c in cs:
            t=perf_counter(); w,conv=fit(tr[1],tr[2],c)
            pred=softmax(val[1]@w).argmax(axis=1)
            metrics=score(val[2],pred)
            rows.append({'C':c,**conv,'seconds':perf_counter()-t,**metrics})
        best=max(rows,key=lambda r:(r['accuracy'],-r['C']))
        candidates[filename]={'train_count':len(tr[0]),'selected_C':best['C'],'selection':'highest validation Accuracy; ties choose smaller C','candidates':rows}
    # Compare mean selected accuracies against Stage 4 acceptance reference.
    expected_acc={'05pct':0.7593,'10pct':0.7807,'20pct':0.7989,'40pct':0.8155,'train.csv':0.8337}
    deltas={}
    for budget,target in expected_acc.items():
        key='train.csv' if budget=='train.csv' else budget
        runs = ([candidates['train.csv']] if key == 'train.csv' else
                [v for n,v in candidates.items() if n.endswith(key+'.csv')])
        require(len(runs) == (1 if key == 'train.csv' else 3), 'Incomplete seed set')
        if runs:
            actual=float(np.mean([max(r['candidates'],key=lambda x:(x['accuracy'],-x['C']))['accuracy'] for r in runs]))
            deltas[budget]={'reference_accuracy':target,'reproduced_accuracy':actual,'delta_percentage_points':round((actual-target)*100,2),'matches_reference_rounded_2dp':round(actual*100,2)==round(target*100,2)}
    payload={'stage':'4_cpu_linear_probe_baseline','python':platform.python_version(),'numpy':np.__version__,'device':'CPU','reference_sha256':sha256(ref),'stage3_reference_manifest_sha256':sha256(ref_manifest),'stage3_audit_sha256':sha256(stage3/'audit.json'),'stage1_audit_sha256':sha256(a.stage1/'audit.json'),'validation_policy':'all C selected by validation Accuracy; ties choose smallest C; no test split loaded','wall_seconds':perf_counter()-started,'runs':candidates,'reproduction_deltas':deltas}
    a.output.mkdir(parents=True)
    (a.output/'metrics.json').write_text(json.dumps(payload,indent=2)+'\n',encoding='utf-8')
    require(len(candidates)==13 and all(x['matches_reference_rounded_2dp'] for x in deltas.values()),
            'Stage 4 baseline mismatch')
    print(json.dumps({'output':str(a.output),'runs':len(candidates),'deltas':deltas},indent=2))

if __name__=='__main__': main()
