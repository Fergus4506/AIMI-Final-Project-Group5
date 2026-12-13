"""Stage 5.1 validation-only head experiment. Execute replay, main, then conditional rescue."""
import argparse
import csv
import hashlib
import json
import random
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler
from stage5_heads import (Attention, ROOT, DEFAULT_FEATURES, DEFAULT_STAGE1,
                          DEFAULT_OUTPUT, read_manifest, score, sha256, SEEDS, BUDGETS)

FEATURE_HASH = '64251c490fbc562ac9741bedb401d4e64dbbbcb460ca34fe9f92cf819954028f'
OUT = ROOT/'artifacts/aptos_lp/stage5_1/run01'
MODELS = ROOT/'models/stage5_1/run01'
RATES = ('1e-4','5e-4','1e-3')
HEADS = ('B2-P','B3','B4')


def data():
    assert sha256(DEFAULT_FEATURES)==FEATURE_HASH
    meta=json.loads((DEFAULT_STAGE1/'audit.json').read_text())['manifests']
    def read(name):
        p=DEFAULT_STAGE1/name
        keys,y=read_manifest(p,meta[name])
        with p.open(encoding='utf-8-sig') as f:
            pixels=[r['pixel_sha256'] for r in csv.DictReader(f)]
        return keys,y,pixels
    train,labels,tr_hash=read('train.csv')
    valid,vy,va_hash=read('validation.csv')
    assert len(set(train+valid))==len(set(tr_hash+va_hash))==2804
    assert np.bincount(vy).tolist()==[216,40,111,21,33]
    with np.load(DEFAULT_FEATURES,allow_pickle=False) as z:
        assert z['image_ids'].tolist()==train+valid
        x=z['features']
    assert x.shape==(2804,10,384) and x.dtype==np.float32 and np.isfinite(x).all()
    pos={k:i for i,k in enumerate(train)}
    splits={}
    for b in BUDGETS:
        for seed in SEEDS:
            key=f'seed{seed}_{b:02d}pct.csv'
            ids,y,pixels=read(key)
            ix=[pos[k] for k in ids]
            assert len(ix)=={10:238,40:953}[b] and np.array_equal(labels[ix],y)
            assert pixels==[tr_hash[i] for i in ix]
            splits[b,seed]=(ix,y,meta[key]['sha256'])
    return x,valid,vy,splits


def signature(layer):
    h=hashlib.sha256()
    for v in layer.parameters():
        h.update(v.detach().numpy().tobytes())
    return h.hexdigest()


def forward(net,x):
    return (net(x),None) if x.ndim==2 else net(x)


@torch.no_grad()
def evaluate(net,x,y):
    z,a=forward(net,x)
    p=z.argmax(1).numpy()
    metrics=score(y.numpy(),p)
    metrics.update(loss=F.cross_entropy(z,y).item(),counts=np.bincount(p,minlength=5).tolist())
    return metrics,p,a


def run(bundle,phase,m,b,seed,rate,kind):
    start=perf_counter()
    path=Path(m)/str(b)/str(seed)/rate/kind
    dest=OUT/path
    weights=MODELS/path
    assert dest.resolve().is_relative_to(OUT) and weights.resolve().is_relative_to(MODELS)
    resume=phase=='main' and rate=='1e-4' and m!='B2-P'
    record=dest/'metrics.json'
    if record.exists() and json.loads(record.read_text())['stop']!='replay':
        raise FileExistsError(record)
    dest.mkdir(parents=True,exist_ok=resume)
    weights.mkdir(parents=True,exist_ok=resume)
    raw,valid,vy,splits=bundle
    ix,labels,manifest=splits[b,seed]
    x,vx=raw[ix],raw[-421:]
    if m=='B2-P':
        x,vx=x.mean(1),vx.mean(1)
    x,y,vx,vy=map(torch.from_numpy,(x,labels,vx,vy))
    random.seed(seed)
    torch.manual_seed(seed)
    net=Attention(m=='B4')
    if m=='B2-P':
        net=net.classifier
    head=net if m=='B2-P' else net.classifier
    init=signature(head)
    proj=None if m=='B2-P' else signature(net.projection)
    gen=torch.Generator().manual_seed(seed)
    cw=len(y)/(5*torch.bincount(y).float())
    sampler=None
    if kind=='sampler':
        sampler=WeightedRandomSampler(cw[y],len(y),replacement=True,generator=gen)
    loader=DataLoader(TensorDataset(x,y,torch.arange(len(y))),batch_size=32,
                      shuffle=sampler is None,sampler=sampler,generator=gen,num_workers=0)
    opt=torch.optim.AdamW(net.parameters(),lr=float(rate),weight_decay=.01)
    info=dict(model=m,budget=b,seed=seed,lr=rate,loss=kind,init_head=init,init_projection=proj,
              manifest=manifest,feature_sha256=FEATURE_HASH,params=sum(p.numel() for p in net.parameters()))
    states,preds={},dict(image_ids=np.asarray(valid),truth=vy.numpy())
    curve=[]
    base_time=0
    if resume:
        old=json.loads(record.read_text())
        assert old['stop']=='replay' and all(old[k]==v for k,v in info.items())
        states=torch.load(weights/'states.pt',weights_only=True)
        net.load_state_dict(states[20])
        st=torch.load(weights/'resume.pt',weights_only=True)
        opt.load_state_dict(st['optimizer'])
        gen.set_state(st['generator'])
        torch.set_rng_state(st['rng'])
        curve=old['curve']
        base_time=old['seconds']
        with np.load(dest/'predictions.npz') as z:
            preds=dict(z)
    end={'replay':20,'main':200,'rescue':100}[phase]
    stop={'replay':'replay','main':'limit','rescue':'fixed'}[phase]
    best=float('inf')
    stale=0
    for epoch in range(len(curve)+1,end+1):
        net.train()
        norms=[]
        order=[]
        for xb,yb,indices in loader:
            order.extend(indices.tolist())
            opt.zero_grad(set_to_none=True)
            logits,_=forward(net,xb)
            if kind=='focal':
                ce=F.cross_entropy(logits,yb,reduction='none')
                loss=((1-(-ce).exp()).square()*ce).mean()
            else:
                loss=F.cross_entropy(logits,yb,weight=cw if kind=='weighted' else None)
            loss.backward()
            norms.append(sum(t.grad.detach().square().sum().item() for t in net.parameters())**.5)
            assert np.isfinite(norms[-1]) and torch.isfinite(loss)
            opt.step()
        assert all(torch.isfinite(v).all() for v in net.parameters())
        if epoch==1:
            assert signature(head)!=init
        net.eval()
        train,_,_=evaluate(net,x,y)
        val,p,a=evaluate(net,vx,vy)
        curve.append(dict(epoch=epoch,steps=epoch*len(loader),grad=max(norms),
                          order=hashlib.sha256(np.array(order,dtype='<i4').tobytes()).hexdigest(),
                          train=train,val=val))
        if epoch>=100 and epoch%5==0:
            if best-val['loss']>=.0001:
                best,stale=val['loss'],0
            else:
                stale+=1
            if stale>=6:
                stop='platform'
        if (phase=='replay' and epoch%5==0) or (phase=='main' and epoch in (20,25,50,75,100)) or epoch==end or stop=='platform':
            states[epoch]={k:t.clone() for k,t in net.state_dict().items()}
            preds[f'pred_{epoch}']=p
            if a is not None:
                preds[f'attention_{epoch}']=a.numpy()
        if kind=='sampler':
            preds[f'order_{epoch}']=np.array(order)
        if stop=='platform':
            break
    if phase=='replay':
        prior=DEFAULT_OUTPUT/m/str(b)/str(seed)
        old=json.loads((prior/'metrics.json').read_text())
        for r in old['candidates']:
            for k in ('accuracy','macro_f1','recall','confusion_matrix'):
                assert np.allclose(curve[r['epoch']-1]['val'][k],r[k],rtol=0,atol=1e-6),(path,k)
        assert old['selected']['epoch']==20
        with np.load(prior/'predictions.npz') as z:
            assert np.array_equal(z['pred'],preds['pred_20'])
        torch.save(dict(optimizer=opt.state_dict(),generator=gen.get_state(),rng=torch.get_rng_state()),weights/'resume.pt')
    torch.save(states,weights/'states.pt')
    np.savez_compressed(dest/'predictions.npz',**preds)
    info.update(curve=curve,stop=stop,seconds=base_time+perf_counter()-start)
    record.write_text(json.dumps(info,allow_nan=False))
    print(path,stop,epoch,round(info['seconds'],2),flush=True)


def main():
    phase=argparse.ArgumentParser(description=__doc__)
    phase.add_argument('mode',choices=['replay','main','rescue'])
    mode=phase.parse_args().mode
    assert Path.cwd()==ROOT and Path(sys.prefix).resolve()==ROOT/'.venv'
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    bundle=data()
    if mode=='main':
        assert (OUT/'env/replay.ok').is_file()
    if mode=='rescue':
        decisions=json.loads((OUT/'decisions.json').read_text())
        for b in BUDGETS:
            m=decisions[str(b)]['trigger']
            if m:
                assert m in ('B3','B4')
                for head in ('B2-P',m):
                    for seed in SEEDS:
                        for kind in ('weighted','focal','sampler'):
                            run(bundle,mode,head,b,seed,'1e-4',kind)
        return
    for rate in (RATES if mode=='main' else RATES[:1]):
        for head in (HEADS if mode=='main' else HEADS[1:]):
            for b in BUDGETS:
                for seed in SEEDS:
                    run(bundle,mode,head,b,seed,rate,'ce')


if __name__=='__main__':
    main()
