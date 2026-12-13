"""Frozen APTOS train/validation views. Calibrate first, then confirm the crop."""
from pathlib import Path
import csv
import hashlib
import importlib.util
import json
import sys
import time

root = Path(__file__).resolve().parents[1]
venv = root / '.venv'
if Path.cwd() != root or Path(sys.prefix).resolve() != venv or venv.resolve().parent != root:
    raise SystemExit('Run from repo using root .venv')
modules = ['numpy', 'torch', 'torchvision', 'timm', 'PIL']
specs = {m: importlib.util.find_spec(m) for m in modules}
bad = [m for m,s in specs.items() if not s or not s.origin or not Path(s.origin).resolve().is_relative_to(venv)]
if bad:
    raise SystemExit('Missing or outside repo .venv: ' + ', '.join(bad))

import numpy as np
import torch
import torchvision
import timm
from PIL import Image, ImageOps, __version__ as pillow_version
from torchvision.transforms import v2
from extract_stage4 import MODEL, SIZE

versions = (torch.__version__, torchvision.__version__, timm.__version__,
            pillow_version, np.__version__, torch.version.cuda)
if versions != ('2.11.0+cu128', '0.26.0+cu128', '1.0.31', '13.0.0', '2.3.5', '12.8'):
    raise SystemExit(f'Unexpected Stage 4 versions: {versions}')
if not torch.cuda.is_available() or 'RTX 4070' not in torch.cuda.get_device_name():
    raise SystemExit('Expected RTX 4070 with CUDA')
base = root / 'artifacts/aptos_lp'
ck = root / 'models/retfoundgreen_statedict.pth'
audit = json.loads((base/'pilot_import/stage4/audit.json').read_text())
assert ck.resolve().is_relative_to(root)
assert hashlib.sha256(ck.read_bytes()).hexdigest() == audit['checkpoint']['sha256']
torch.set_num_threads(1)
model = timm.create_model(MODEL, img_size=SIZE, num_classes=0, pretrained=False)
state = torch.load(ck, map_location='cpu', weights_only=True)
model.load_state_dict(state.get('state_dict', state), strict=True)
model.global_pool = 'avg'
model.requires_grad_(False).eval().cuda()

from concurrent.futures import ThreadPoolExecutor
from collections import deque
from PIL import ImageDraw
import argparse
import subprocess

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--run', default='run01')
parser.add_argument('--batch', type=int, choices=[1,2,4,8], default=8)
parser.add_argument('--workers', type=int, default=4)
parser.add_argument('--resume', action='store_true')
args = parser.parse_args()
out = base/'stage5/features'/args.run
assert out.resolve().parent == base/'stage5/features' and 1 <= args.workers <= 6
out.mkdir(parents=True,exist_ok=args.resume)
assert not (out/'features.npz').exists()
stage1 = base/'stage1_venv'
manifests = json.loads((stage1/'audit.json').read_text())['manifests']
def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def load(split):
    p=stage1/(split+'.csv')
    assert digest(p)==manifests[p.name]['sha256']
    with p.open(encoding='utf-8-sig',newline='') as stream:
        return list(csv.DictReader(stream))

rows=load('train')+load('validation')
ids=np.asarray([r['image_id'] for r in rows])
assert len(rows)==len(set(ids))==2804
config=dict(checkpoint=digest(ck),script=digest(Path(__file__)),crop='max RGB > 12 in 160x160 preview, >= 3% occupancy on each axis, pad 4% of frame, reject spans below 50%',
            views='global, then nine 392x392 tiles in row-major order from 1176x1176',
            train=digest(stage1/'train.csv'),validation=digest(stage1/'validation.csv'),
            versions=versions,workers=args.workers,batch=args.batch,device=torch.cuda.get_device_name())
if args.resume:
    assert json.loads((out/'config.json').read_text())==json.loads(json.dumps(config))
else:
    (out/'config.json').write_text(json.dumps(config,indent=2))
resize_small=v2.Resize(SIZE,antialias=True)
resize_big=v2.Resize((1176,1176),antialias=True)
to_tensor=v2.PILToTensor()
def prepare(row, example=False):
    t=time.perf_counter()
    p=root/'data/raw/aptos2019/train_images'/(row['image_id']+'.png')
    assert p.resolve().is_relative_to(root)
    with Image.open(p) as im:
        img=ImageOps.exif_transpose(im).convert('RGB')
    h=hashlib.sha256(str(img.size).encode('ascii'))
    h.update(img.tobytes())
    if h.hexdigest()!=row['pixel_sha256']:
        raise ValueError('Image changed: '+row['image_id'])
    mid=time.perf_counter()
    mask=np.asarray(img.resize((160,160),Image.Resampling.BILINEAR)).max(2)>12
    def bounds(axis,size):
        ix=np.flatnonzero(mask.mean(axis)>=0.03)
        if len(ix)==0 or ix[-1]-ix[0]+1<80:
            return 0,size
        return max(0,int((ix[0]/160-.04)*size)),min(size,int(np.ceil(((ix[-1]+1)/160+.04)*size)))
    l,r=bounds(0,img.width)
    u,b=bounds(1,img.height)
    box=(l,u,r,b)
    crop=img.crop(box)
    x=to_tensor(crop)
    large=resize_big(x).reshape(3,3,392,3,392).permute(1,3,0,2,4).reshape(9,3,392,392)
    views=torch.cat((resize_small(x)[None],large))
    info=[row['image_id'],img.width,img.height,*box,mid-t,time.perf_counter()-mid]
    if example:
        ImageDraw.Draw(img).rectangle(box,outline='lime',width=max(2,img.width//100))
        return views,info,img.resize((156,156)),crop.resize((156,156))
    return views,info

def free_mb():
    return int(subprocess.check_output(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits']).splitlines()[0])

@torch.inference_mode()
def process(pool, records, calibration=False):
    it=iter(records)
    pending=deque()
    def submit():
        row=next(it,None)
        if row is not None:
            pending.append(pool.submit(prepare,row))
    for _ in range(args.workers+2):
        submit()
    times=[]
    features=[]
    gpu=wait=0.
    batch=args.batch
    t=time.perf_counter()
    buffer=torch.empty((0,3,392,392),dtype=torch.uint8)
    while pending:
        t0=time.perf_counter()
        x,info=pending.popleft().result()
        wait+=time.perf_counter()-t0
        submit()
        times.append(info)
        buffer=torch.cat((buffer,x))
        while len(buffer)>=batch or (not pending and len(buffer)):
            input_batch,buffer=buffer[:batch],buffer[batch:]
            t0=time.perf_counter()
            value=model(input_batch.cuda().float().div_(255).sub_(.5).div_(.5)).cpu()
            gpu+=time.perf_counter()-t0
            features.append(value)
    a=torch.cat(features).numpy().reshape(len(records),10,384)
    assert np.isfinite(a).all() and (np.linalg.norm(a,axis=2)>0).all()
    elapsed=time.perf_counter()-t
    stats=dict(seconds=elapsed,images=len(records),views=len(records)*10,
               gpu_with_transfer_s=gpu,wait_s=wait,decode_hash_worker_s=sum(x[-2] for x in times),
               preprocessing_worker_s=sum(x[-1] for x in times),free_mb=free_mb(),
               peak_allocated=torch.cuda.max_memory_allocated(),peak_reserved=torch.cuda.max_memory_reserved())
    return a,times,stats

with ThreadPoolExecutor(args.workers) as pool:
    if not args.resume:
        sheet=Image.new('RGB',(312*3,156*4))
        for j,k in enumerate(range(0,2383,200)):
            _,_,before,after=prepare(rows[k],True)
            sheet.paste(before,(j%3*312,j//3*156))
            sheet.paste(after,(j%3*312+156,j//3*156))
        sheet.save(out/'crop.png')
        process(pool,rows[:4])
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        x,_,stats=process(pool,rows[4:44],True)
        stats['estimate_minutes']=stats['seconds']*len(rows)/40/60
        print('Calibration',stats,flush=True)
        (out/'calibration.json').write_text(json.dumps(stats,indent=2))
    if not (out/'approved').is_file():
        print('Inspect crop.png and calibration.json, then create approved to release extraction.',flush=True)
        for _ in range(1200):
            if (out/'approved').is_file():
                break
            time.sleep(1)
        else:
            raise SystemExit('Resume after approval')
    assert (out/'calibration.json').is_file()
    start=time.perf_counter()
    pieces=[]
    details=[]
    timings=[]
    for i in range(0,len(rows),80):
        path=out/f'chunk_{i:04d}.npz'
        if not path.exists():
            a,info,stats=process(pool,rows[i:i+80])
            tmp=path.with_suffix('.tmp.npz')
            np.savez(tmp,features=a,info=json.dumps(info),stats=json.dumps(stats))
            tmp.replace(path)
        with np.load(path,allow_pickle=False) as z:
            pieces.append(z['features'])
            details.extend(json.loads(str(z['info'])))
            timings.append(json.loads(str(z['stats'])))
        print(len(details),'of',len(rows),'elapsed',round(time.perf_counter()-start),'s, free MiB',timings[-1]['free_mb'],flush=True)
    assert [r[0] for r in details]==ids.tolist()
    all_x=np.concatenate(pieces)
    assert all_x.shape==(2804,10,384) and all_x.dtype==np.float32
    with (out/'crops.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow('image_id width height left top right bottom decode_hash_s preprocess_s'.split())
        w.writerows(details)
    np.savez(out/'features.npz',image_ids=ids,features=all_x)
    (out/'summary.json').write_text(json.dumps(dict(chunks=timings,sha256=digest(out/'features.npz'),
        seconds=sum(t['seconds'] for t in timings),shape=all_x.shape),indent=2))
