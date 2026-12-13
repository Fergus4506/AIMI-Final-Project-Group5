"""Audit A1 updates and recompute validation scores from saved predictions."""
import csv, json, hashlib
import numpy as np
import torch
from stage6_cache import ROOT, BASE, OUT, digest
from stage6_train import WEIGHTS, TARGET, CONFIG, schedule, setup

def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))

def main():
    report=OUT/'eval/main'
    source=BASE/'stage1_venv/validation.csv'
    assert digest(source)==read(source.parent/'audit.json')['manifests'][source.name]['sha256']
    with source.open(encoding='utf-8-sig') as f:
        rows=list(csv.DictReader(f))
    truth=np.array([int(r['grade']) for r in rows])
    ids=[r['image_id'] for r in rows]
    assert np.bincount(truth).tolist()==[216,40,111,21,33]
    history=read(TARGET/'history.json')
    assert len(history)==20 and read(TARGET/'final.json')['config']==CONFIG
    for epoch,entry in enumerate(history):
        assert entry['steps']==131 and entry['images']==4167 and entry['epoch']==epoch+1
        assert 0<entry['loss']<float('inf') and 0<entry['grad_max']<float('inf')
        order,masks=schedule(epoch,4167)
        assert np.array_equal(np.sort(order),np.arange(4167))
        for a,key in [(order,'order_sha'),(masks,'mask_sha')]:
            assert hashlib.sha256(a.tobytes()).hexdigest()==entry[key]
    ck=WEIGHTS/'student.pth'
    assert digest(ck)==read(TARGET/'final.json')['sha256']
    net,_=setup()
    before=net.blocks[-1].mlp.fc2.weight.clone()
    net.load_state_dict(torch.load(ck,weights_only=True,map_location='cpu'),strict=True)
    assert not torch.equal(before,net.blocks[-1].mlp.fc2.weight)
    assert all(p.isfinite().all() for p in net.parameters())
    assert digest(TARGET/'features.npz')==read(TARGET/'extract.json')['sha256']
    indices=[0,31,432,1184,1970,2118,2244,2382]
    x=np.load(OUT/'pool.npy',mmap_mode='r')[indices]
    with torch.inference_mode(),np.load(TARGET/'features.npz') as saved:
        features=net(torch.from_numpy(x).cuda().float().div_(255).sub_(.5).div_(.5)).cpu().numpy()
        np.testing.assert_allclose(saved['features'][indices],features,atol=1e-5)
    with (report/'summary.csv').open(encoding='utf-8-sig') as f:
        gates={(r['budget'],r['arm']):r for r in csv.DictReader(f) if r['arm'].endswith('GATE')}
    for b in (10,40):
        values={}
        for arm in ('A0','A1'):
            scores=[]
            for seed in (17,42,2026):
                prefix=f'{arm}_{b}_{seed}_'
                info=read(report/(prefix+'metrics.json'))
                with np.load(report/(prefix+'predictions.npz')) as z:
                    assert z['image_ids'].tolist()==ids and np.array_equal(z['truth'],truth)
                    pred=z['pred']
                assert pred.shape==(421,) and np.isin(pred,np.arange(5)).all()
                cm=np.bincount(truth*5+pred,minlength=25).reshape(5,5)
                recall=cm.diagonal()/cm.sum(1)
                f1=(2*cm.diagonal()/(cm.sum(0)+cm.sum(1))).mean()
                selected=info['selected']
                assert [c['C'] for c in info['candidates']]==[.01,.1,1.,10.]
                assert selected==max(info['candidates'],key=lambda x:x['accuracy'])
                assert cm.tolist()==selected['confusion_matrix']
                line=[cm.trace()/421,f1,*recall]
                np.testing.assert_allclose(line,[selected['accuracy'],selected['macro_f1'],*selected['recall']],atol=1e-10)
                scores.append(line)
            values[arm]=np.array(scores)
            print(b,arm,np.round(100*values[arm].mean(0),3),'DR3 hits',np.rint(values[arm][:,5]*21))
        a,r=values['A1'],values['A0']
        delta=(a-r).mean(0)
        accepted=((a[:,0]>r[:,0]).sum()>=2 and delta[1]>=-.01 and a[:,2:].min()>0 and
                  (delta[0]>=.01 or (a[:,0].mean()>=351/421 and delta[0]>0)))
        gate=gates[str(b),'A1_vs_A0_GATE']
        assert str(bool(accepted))==gate['pass']
        np.testing.assert_allclose([float(gate[k]) for k in ('delta_accuracy_pp','delta_macro_f1_pp')],100*delta[:2],atol=1e-9)
        print('delta pp',100*delta[:2],'pass',accepted)
    print('PASS: 20 epochs, 2620 updates, 12 LP selections and paired decisions')

if __name__=='__main__':
    main()
