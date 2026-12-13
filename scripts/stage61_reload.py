"""Rebuild scores from saved states, without validation grades."""
import hashlib
import sys
import numpy as np
import torch
from stage5_heads import Attention
from stage61_run import ROOT, RUN, GROUPS, MODELS, inputs, group, verify, sha, read


def main():
    assert ROOT==ROOT.cwd() and str(ROOT/'.venv').lower()==sys.prefix.lower()
    torch.set_num_threads(1)
    verify('locked.json')
    verify('sealed.json')
    arrays=inputs()
    count=0
    for b,s in GROUPS:
        p=RUN/str(b)/str(s)
        w=MODELS/str(b)/str(s)
        ids,g,l,y,folds=group(arrays,b,s)
        n=len(y)
        splits=read(p/'fold_hashes.json')
        with np.load(p/'data.npz') as z:
            assert np.array_equal(z['ids'],ids)
            base=read(w/'base/metadata.json')['models']
            assert base['C0']['selection']['best_C']==read(w/'base/final.json')['models']['C0']['validation']['best_C']
            for k in range(6):
                if k<5:
                    idx=np.flatnonzero(folds==k)
                    for tag,mask in [('held',folds==k),('train',folds!=k)]:
                        assert splits[k][tag]==hashlib.sha256(ids[:n][mask].tobytes()).hexdigest()
                        assert np.bincount(y[mask],minlength=5).min()>0
                    meta=base['C0']['folds'][k]
                    inner=np.array(meta['inner_folds'])
                    for j in range(3):
                        assert np.bincount(y[folds!=k][inner==j],minlength=5).min()>0
                    trials=meta['inner_candidates']
                else:
                    idx=np.arange(n,n+421)
                    meta=base['C0']['selection']
                    trials=meta['candidates']
                assert [r['C'] for r in trials]==[.01,.1,1.,10.]
                assert max(trials,key=lambda r:r['accuracy'])['C']==meta['best_C']
                for name in ('C0','C1','C2','C2-G','C7'):
                    if name not in z:
                        assert name=='C7'
                        continue
                    d=w/('attention' if name=='C7' else 'base')
                    path=d/f"{name}_{'fold'+str(k) if k<5 else 'validation'}.pt"
                    if k<5:
                        assert sha(path)==read(d/'metadata.json')['models'][name]['folds'][k]['state_sha256']
                    state=torch.load(path,map_location='cpu',weights_only=True)
                    if name=='C0':
                        logits=torch.from_numpy(np.c_[g[idx],np.ones(len(idx))]) @ state['weights']
                    elif name=='C7':
                        net=Attention(True)
                        net.load_state_dict(state)
                        logits,alpha=net.eval()(torch.from_numpy(l[idx]))
                        assert alpha.shape==(len(idx),9,5) and alpha.min()>=0 and (alpha.sum(1)-1).abs().max()<=1e-6
                    else:
                        x=g[idx] if name=='C2-G' else l[idx].mean(1)
                        logits=torch.from_numpy(x) @ state['weight'].T + state['bias']
                    np.testing.assert_allclose(logits.softmax(-1).numpy(),z[name][idx],atol=1e-6,rtol=0)
                    count+=1
    print('PASS: reloaded',count,'heads; matched scores, splits and C selections')


if __name__=='__main__':
    with torch.inference_mode():
        main()
