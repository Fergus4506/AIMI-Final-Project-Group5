"""Blind stage. No grading manifests or earlier predictions are inputs."""
import sys,time,hashlib,subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from stage8_common import (BASE,RUN,SETS,SEEDS,GROUPS,sources,read,write,sha,
                           check,publish,test,np)
assert not (RUN/'score.lock').exists()
RUN.mkdir(parents=True,exist_ok=True)
log=(RUN/'access.log').open('a',encoding='utf8',buffering=1)


def audit(event,args):
    if event=='open':
        p=str(args[0]).replace(chr(92),'/').lower()
        if 'artifacts/' in p or 'data/raw/' in p or 'models/' in p:
            log.write(p+'\n')
            if ('pilot_import/stage3/' in p or p.endswith(('/test.csv','/validation.csv'))
                    or 'groundtruth' in p or 'ground truth' in p):
                raise PermissionError(p)


sys.addaudithook(audit)
import torch
from PIL import Image,ImageOps
import stage7_tokens as base
import stage64_tokens as adapt
import stage64_cd as cd
import stage66_fusion as fusion
from stage6_cache import rows,resize
from stage7_data import manifest,group
from stage7_lp import softmax


def decode(p):
    with Image.open(p) as raw:
        im=ImageOps.exif_transpose(raw).convert('RGB')
        h=hashlib.sha256(str(im.size).encode('ascii'))
        h.update(im.tobytes())
        return resize(im).numpy(), h.hexdigest()


def models(d):
    train=manifest('train.csv')
    assert len(train)==2383
    lp={}
    heads={}
    for item in d['linear']:
        f=Path(item['path'])
        fit=read(f.with_name('fit.json'))
        assert sha(BASE/'stage1_venv'/fit['train_manifest'])==fit['train_manifest_sha256']
        assert item['C']==(.01,.1,1,10)[item['index']]
        name='M1' if item['budget']==100 else 'M0_'+str(item['seed'])
        lp[name]=np.load(f)[item['index']]
    for item,file,s in zip(d['heads'],d['training_groups'],SEEDS,strict=True):
        assert item['seed']==s
        y,_,idx=group(train,40,s)
        with np.load(file) as a:
            assert np.array_equal(a['rows'],idx) and np.array_equal(a['y'],y)
        nets=[]
        for p in item['models']:
            model=cd.network('D-Count',y,s,'cuda')
            model.load_state_dict(torch.load(p,map_location='cpu',weights_only=True)['state'])
            nets.append(model.eval())
        heads['M6_'+str(s)]=nets,np.asarray(read(item['params'])['w'])
    return lp,heads


@torch.inference_mode()
def main():
    start=time.time()
    test()
    d=sources()
    a0,modules=base.build_cpu()
    a1,_=base.build_cpu()
    a1.load_state_dict(torch.load(d['student'],map_location='cpu',weights_only=True))
    for net in (a0,a1):
        base.setup_cuda(net)
    lp,heads=models(d)
    pool=rows()
    seen={r['pixel_sha256'] for r in pool}
    known={r['image_id'] for r in pool}
    pilot=BASE/'pilot_import/stage4'
    splits=read(pilot/'audit.json')['splits']
    origin={'scripts':{p.name:sha(p) for p in Path('scripts').glob('*.py')},
            'version':subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
            'gpu':torch.cuda.get_device_name(),'torch':str(torch.__version__),
            'modules':modules,'python':sys.version,'groups':{p:sha(p) for p in d['training_groups']}}
    path=RUN/'origin.json'
    if path.exists():
        assert read(path)==origin
    else:
        write(path,origin)
    print('G0/G1 ready',origin['gpu'],flush=True)
    for ds,n in SETS.items():
        k=ds+'_test'
        p=pilot/(k+'.npz')
        assert sha(p)==splits[k]['feature_sha256']
        with np.load(p) as z:
            assert set(z.files)=={'image_ids','features'}
            ids=z['image_ids']
            ref=z['features']
        assert len(set(ids))==len(ids)==n and not known.intersection(ids)
        known.update(ids)
        paths=[Path('data/raw/aptos2019/train_images')/(i+'.png') if ds=='aptos' else
               Path('data/raw/idrid/B. Disease Grading/1. Original Images/b. Testing Set')/(i+'.jpg') for i in ids]
        inputs={str(p):sha(p) for p in paths}
        src=RUN/(ds+'_inputs.json')
        if src.exists():
            assert read(src)==inputs
        else:
            write(src,inputs)
        pending={}
        for g in GROUPS:
            file=RUN/f'{ds}_{g}.npz'
            if file.exists():
                with np.load(file) as z:
                    assert np.array_equal(z['ids'],ids)
                    assert np.array_equal(check(ids,z['p'],n),z['pred'])
                assert file.with_suffix('.sha').read_text()==sha(file)
            else:
                pending[g]=[]
        hashes=[]
        if pending:
            with ThreadPoolExecutor(3) as ex:
                for i in range(0,n,8):
                    imgs,px=zip(*ex.map(decode,paths[i:i+8]))
                    hashes.extend(px)
                    x=np.stack(imgs)
                    features=a0(base.pilot_input(x,'cuda')).cpu().numpy()
                    assert np.isfinite(features).all()
                    sim=(features*ref[i:i+8]).sum(1)/(np.linalg.norm(features,axis=1)*np.linalg.norm(ref[i:i+8],axis=1))
                    assert sim.min()>.999
                    seq=a1.forward_features(adapt.image_input(x))
                    pooled=a1.forward_head(seq)
                    for g in pending:
                        if g in lp:
                            probs=softmax(np.column_stack((features,np.ones(len(x))))@lp[g])
                        else:
                            nets,w=heads[g]
                            raw=np.stack([net(pooled,seq[:,base.PREFIX:]).softmax(1).cpu().numpy()
                                          for net in nets],1).astype(np.float64)
                            probs=fusion._mix(raw,w)
                        pending[g].append(probs)
                    if i%80==0:
                        print(ds,i+len(x),n,round(time.time()-start,1),flush=True)
            publish(RUN/f'{ds}_pixels.npz',hashes=np.array(hashes))
        else:
            hashes=np.load(RUN/f'{ds}_pixels.npz')['hashes']
        assert len(set(hashes))==n and not seen.intersection(hashes)
        seen.update(hashes)
        for g,parts in pending.items():
            p=np.concatenate(parts)
            file=RUN/f'{ds}_{g}.npz'
            publish(file,ids=ids,p=p,pred=check(ids,p,n))
            with file.with_suffix('.sha').open('x') as f:
                f.write(sha(file))
    seal={p.name:sha(p) for p in RUN.iterdir() if p.suffix in ('.npz','.json') and p.name!='blind.json'}
    write(RUN/'blind.json',seal)
    print('sealed',len(seal),time.time()-start)


if __name__=='__main__':
    main()
