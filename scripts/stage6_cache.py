"""Build lossless uint8 resized views from the audited unlabelled pool."""
import csv, hashlib, json, sys, time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import torch
from torchvision.transforms import v2
from PIL import Image, ImageOps

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'artifacts/aptos_lp'
OUT=BASE/'stage6/run01'
POOL=BASE/'stage4/pool/run01/pool.csv'
SHA='9a5e5f158c0861fd7aadac6aadd036e2ebc0debccac0e5fc86c2fdc83d8f47d6'
assert ROOT==Path.cwd() and Path(sys.prefix).resolve()==ROOT/'.venv'
assert OUT.resolve().is_relative_to(ROOT) and POOL.resolve().is_relative_to(ROOT)
resize=v2.Compose([v2.PILToTensor(),v2.Resize((392,392),antialias=True)])

def digest(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()

def rows():
    assert digest(POOL)==SHA
    with POOL.open(encoding='utf-8-sig') as f:
        data=list(csv.DictReader(f))
    assert set(data[0])=={'image_id','source','width','height','pixel_sha256'}
    assert len(data)==len(set(r['image_id'] for r in data))==len(set(r['pixel_sha256'] for r in data))==4167
    assert [r['source'] for r in data]==['train_images']*2383+['test_images']*1784
    audit=json.loads(POOL.with_name('audit.json').read_text())
    assert all(audit['overlap'][s+'_pool_'+k]==0 for s in ('validation','test','idrid') for k in ('image_id','pixel_sha256'))
    return data

def decode(r):
    p=ROOT/'data/raw/aptos2019'/r['source']/(r['image_id']+'.png')
    assert p.resolve().is_relative_to(ROOT/'data/raw/aptos2019')
    with Image.open(p) as img:
        x=ImageOps.exif_transpose(img).convert('RGB')
    h=hashlib.sha256(str(x.size).encode('ascii'))
    h.update(x.tobytes())
    assert h.hexdigest()==r['pixel_sha256'],r['image_id']
    return resize(x).numpy()

if __name__=='__main__':
    torch.set_num_threads(1)
    data=rows()
    start=time.perf_counter()
    with ThreadPoolExecutor(2) as workers:
        for tag,items in [('pool',data)]:
            path=OUT/(tag+'.npy')
            assert not path.exists()
            a=np.lib.format.open_memmap(path,mode='w+',dtype=np.uint8,shape=(len(items),3,392,392))
            for i in range(0,len(items),32):
                for j,x in enumerate(workers.map(decode,items[i:i+32])):
                    a[i+j]=x
                a.flush()
                if i%320==0:
                    print(i+len(items[i:i+32]),round(time.perf_counter()-start,2),flush=True)
            del a
            info=dict(count=len(items),sha256=digest(path),pool_sha256=SHA,seconds=time.perf_counter()-start)
            (OUT/'cache.json').write_text(json.dumps(info,indent=2))
            print(info)
