"""Show validation attention weights on the same examples, with no image data embedded."""
from pathlib import Path
import csv
import sys
import json
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
assert Path.cwd()==ROOT and Path(sys.prefix).resolve()==ROOT/'.venv'
base=ROOT/'artifacts/aptos_lp'
stage=base/'stage5'
run=sys.argv[1]
heads=stage/'heads'/run
assert heads.resolve().parent==stage/'heads'
target=ROOT/'reports/aptos_linear_probe/stage5'/run
assert target.resolve().parent==ROOT/'reports/aptos_linear_probe/stage5'
target.mkdir(parents=True,exist_ok=False)
with (base/'stage1_venv/validation.csv').open(encoding='utf-8-sig') as f:
    rows=list(csv.DictReader(f))
ids=[r['image_id'] for r in rows]
truth=np.array([int(r['grade']) for r in rows])
with (stage/'features/run01/crops.csv').open() as f:
    small={r['image_id'] for r in csv.DictReader(f) if min(int(r['width']),int(r['height']))<1176}
mask=np.array([x in small for x in ids])
methods=['B0','B1','B2','B3']+(['B4'] if (heads/'B4').exists() else [])
samples=[int(np.flatnonzero(truth==grade)[0]) for grade in range(5)]
stats=[]
maps=[]
for budget in (10,40):
    for name in methods:
        scores=[]
        for seed in (17,42,2026):
            with np.load(heads/name/str(budget)/str(seed)/'predictions.npz') as z:
                assert z['image_ids'].tolist()==ids and np.array_equal(z['truth'],truth)
                correct=z['pred']==truth
                scores.append([correct[mask].mean(),correct[~mask].mean()])
                if seed==42 and name in ('B3','B4'):
                    a=z['attention']
                    assert np.allclose(a.sum(axis=1),1.) and np.min(a)>=0
                    weights=[a[i] if name=='B3' else a[i,:,truth[i]] for i in samples]
                    maps.append((name,budget,weights,[int(z['pred'][i]) for i in samples]))
        stats.append([budget,name,int(mask.sum()),int((~mask).sum()),*np.mean(scores,axis=0)])
with (target/'resolution.csv').open('w',newline='') as f:
    w=csv.writer(f)
    w.writerow(['budget','method','n_below_1176','n_at_least_1176','mean_accuracy_below','mean_accuracy_at_least'])
    w.writerows(stats)
img=Image.new('RGB',(1110,174+216*len(maps)),'#f7f9fb')
d=ImageDraw.Draw(img)
def label(x,y,text,size=16,color='#152c45',anchor='mm'):
    d.text((x,y),str(text),font=ImageFont.load_default(size=size),anchor=anchor,fill=color)
label(25,29,'APTOS   /   Validation attention by view',26,anchor='lm')
label(25,61,'Seed 42   |   First validation image of each grade   |   B3 shared weights   |   B4 weights for the true grade',16,anchor='lm')
for g,i in enumerate(samples):
    x=220+g*197
    label(x,101,'DR '+str(g),19)
    label(x,126,ids[i],14,'#526579')
for j,(method,budget,weights,pred) in enumerate(maps):
    y=149+j*216
    label(63,y+71,method,23)
    label(63,y+99,str(budget)+'%',18)
    for g,w in enumerate(weights):
        x=220+g*197
        label(x,y+13,f'Full  {w[0]*100:.1f}%')
        for k,p in enumerate(w[1:]):
            r,c=divmod(k,3)
            u,v=x+(c-1)*56,y+54+44*r
            t=min(float(p)/.25,1)
            bg=tuple(round(lo*(1-t)+hi*t) for lo,hi in zip((232,244,248),(10,82,106)))
            d.rectangle((u-27,v-21,u+26,v+20),fill=bg)
            label(u,v,f'{100*p:.1f}',15,'white' if t>.53 else '#152c45')
        label(x,y+183,'Predicted DR '+str(pred[g]),15,'#526579')
label(25,img.height-18,'Cells show percent of total weight, arranged in image order. Color scale saturates at 25%. Weights do not localize lesions.',15,anchor='lm')
img.save(target/'attention.png')
