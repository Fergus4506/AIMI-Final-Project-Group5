"""RTX 4070 benchmark. No validation labels, no test images, one method per process."""
import csv
import hashlib
import io
import json
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
import stage7_tokens as base
import stage64_tokens as adapt
import stage66_fusion as fusion
from stage7_data import manifest
from stage7_audit import RUN, OUT, SRC, HEAD, cd, read
from stage7_lp import softmax

DEST=RUN.parents[1]/'stage7_1/run01/gpu'
DEST.mkdir(exist_ok=True,parents=True)
GIB=2**30
clock=time.perf_counter
sync=torch.cuda.synchronize


def save(path,value):
    temp=path.with_suffix('.tmp')
    temp.write_text(json.dumps(value,allow_nan=False,indent=1),encoding='utf-8')
    temp.rename(path)


def decode(data):
    with Image.open(io.BytesIO(data)) as source:
        return adapt.resize(ImageOps.exif_transpose(source).convert('RGB')).numpy()


def prepare():
    assert base.available_ram()>3*GIB and shutil.disk_usage('.').free>4*GIB
    ids=[row['image_id'] for row in manifest('seed17_40pct.csv')][:256]
    assert len(set(ids))==256
    with np.load(RUN/'data/A0/40/17/train.npz') as z:
        np.testing.assert_array_equal(z['ids'][:256],ids)
    index=[]
    with (DEST/'png.bin').open('wb') as f:
        for item in ids:
            data=(Path('data/raw/aptos2019/train_images')/(item+'.png')).read_bytes()
            index.append([item,len(data),hashlib.sha256(data).hexdigest()])
            f.write(data)
    save(DEST/'sequence.json',index)
    print('PNG bytes',sum(row[1] for row in index),flush=True)


def images():
    data=[]
    with (DEST/'png.bin').open('rb') as stream:
        for item,size,sha in read(DEST/'sequence.json'):
            block=stream.read(size)
            assert hashlib.sha256(block).hexdigest()==sha
            data.append(block)
    return data


def build(m,seed):
    arm='A0' if m in (0,1,7,8) else 'A1'
    net,modules=base.build_cpu()
    if arm=='A1':
        net.load_state_dict(torch.load(adapt.WEIGHTS/'student.pth',map_location='cpu',weights_only=True))
    base.setup_cuda(net)
    transform=adapt.image_input if arm=='A1' else base.image_input
    if m<3:
        b=100 if m==1 else 40
        with (OUT/'val_lp.csv').open(encoding='utf-8-sig') as stream:
            c,=[float(r['C']) for r in csv.DictReader(stream) if
                (int(r['budget']),int(r['seed']),r['method'],r['selected'])==(b,seed,arm,'True')]
        w=np.load(RUN/'lp'/arm/str(b)/str(seed)/'weights.npy')[(.01,.1,1.,10.).index(c)]
        def encode(x):
            return net(x).cpu().numpy()
        def predict(g):
            return softmax(np.column_stack((g,np.ones(len(g)))) @ w)
    else:
        d=RUN/'fit'/arm/'40'/str(seed)/HEAD
        source=(SRC/'folds/40'/str(seed)/HEAD if arm=='A1' else RUN/'data/A0/40'/str(seed))
        with np.load(source/'train.npz') as z:
            y=z['y']
        paths=read(d/'deploy.json')['checkpoints'] if arm=='A1' else [
            d/'final'/f'{e}.pth' for e in (10,20,30,50,100)]
        models=[]
        for path in (paths[-1:] if m==3 else paths):
            model=cd.network(HEAD,y,seed,'cuda')
            model.load_state_dict(torch.load(path,map_location='cpu',weights_only=True)['state'])
            models.append(model.eval())
        if m in (5,6,7):
            params=read(d/'params.json')
            weights=np.array(params['w'])
            temps=np.array(params['temperatures'])
        def encode(x):
            sequence=net.forward_features(x)
            return net.forward_head(sequence),sequence[:,base.PREFIX:]
        def predict(features):
            p=[model(*features).softmax(1).cpu().numpy() for model in models]
            if m==3:
                return p[0]
            raw=np.stack(p,1).astype(np.float64)
            if m in (6,7):
                return fusion._mix(raw,weights)
            if m==5:
                raw=fusion._softmax(np.log(np.maximum(raw,fusion.EPS))/temps[:,None])
            return fusion._normalize(raw.mean(1))
    return transform,encode,predict,modules


@torch.inference_mode()
def measure(m,seed,repeat,phase,workers):
    trial=phase=='calibrate'
    assert base.available_ram()>3*GIB
    data=images()
    start=clock()
    transform,encode,predict,modules=build(m,seed)
    sync()
    load=clock()-start
    print('loaded',load,flush=True)
    warm,n=(5,50) if trial else (30,200)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        def pixels(offset,b):
            if b==1:
                return np.ascontiguousarray(decode(data[offset])[None])
            return np.ascontiguousarray(np.stack(list(pool.map(decode,data[offset:offset+b]))))
        # Prepare once outside timing for the two routes that exclude decoding.
        scaled=np.concatenate([pixels(i,8) for i in range(0,256,8)])
        expected=read(DEST/'sequence.json')[0][0]
        np.testing.assert_array_equal(scaled[0],adapt.valid_pixels(expected))
        for batch in (1,8,16,32) if seed==17 else (1,8):
            for route in ('cached','gpu','e2e'):
                key=f'{phase}_M{m}_{seed}_{repeat}_{batch}_{route}'
                path=DEST/(key+'.json')
                if phase=='retry' and key.rsplit('_',2)[0].split('_')[2]+'_'+str(batch)+'_'+route not in read(DEST/'retry.json'):
                    continue
                if path.exists():
                    continue
                if clock()-start>43200:
                    raise TimeoutError('12 h limit')
                t=clock()
                def run():
                    blocks={}
                    refs={}
                    for offset in range(0,256,batch):
                        x=transform(scaled[offset:offset+batch])
                        feat=encode(x)
                        refs[offset]=predict(feat)
                        if route!='e2e':
                            blocks[offset]=feat if route=='cached' else x
                    del feat,x
                    torch.cuda.empty_cache()
                    low=base.free_vram()
                    resident=torch.cuda.memory_allocated()
                    times=[]
                    for i in range(-warm,n):
                        offset=(i*batch)%256
                        if i==0:
                            sync()
                            torch.cuda.reset_peak_memory_stats()
                        sync()
                        before=clock()
                        if route=='e2e':
                            p=predict(encode(transform(pixels(offset,batch))))
                        elif route=='gpu':
                            p=predict(encode(blocks[offset]))
                        else:
                            p=predict(blocks[offset])
                        sync()
                        ms=(clock()-before)*1000
                        if i>=0:
                            times.append(ms)
                        if abs(p-refs[offset]).max()>1e-6 or not np.array_equal(p.argmax(1),refs[offset].argmax(1)):
                            raise ValueError((key,i,offset,abs(p-refs[offset]).max()))
                        assert np.isfinite(p).all() and p.min()>=0 and abs(p.sum(1)-1).max()<=1e-6
                        if i%10==0:
                            low=min(low,base.free_vram())
                            if base.available_ram()<GIB:
                                raise MemoryError('RAM')
                    return dict(model=f'M{m}',seed=seed,round=repeat,route=route,batch=batch,
                                times=times,warm=warm,load=load,workers=workers,modules=modules,
                                peak_bytes=torch.cuda.max_memory_allocated(),
                                reserved=torch.cuda.max_memory_reserved(),resident=resident,
                                min_free=low,seconds=clock()-t,utc=time.time(),code=base.digest(Path(__file__)))
                result=run()
                save(path,result)
                print(key,round(np.mean(result['times']),4),round(result['seconds'],1),flush=True)


if __name__=='__main__':
    if sys.argv[1]=='prepare':
        prepare()
    else:
        measure(int(sys.argv[2]),int(sys.argv[3]),int(sys.argv[4]),sys.argv[1],int(sys.argv[5]))
