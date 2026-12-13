"""Compare single-view and shared ten-view CPU preparation, no model or held-out data."""
from pathlib import Path
import csv
import sys
import hashlib
import json
import time
from concurrent.futures import ThreadPoolExecutor

root = Path(__file__).resolve().parents[1]
assert root == Path.cwd() and Path(sys.prefix).resolve()==root/'.venv'
import torch
from torchvision.transforms import v2
from PIL import Image, ImageOps
torch.set_num_threads(1)
base=root/'artifacts/aptos_lp'
out=base/'stage5/env'/sys.argv[1]/'decode.json'
assert out.resolve().parent.parent == base/'stage5/env' and not out.exists()
with (base/'stage1_venv/train.csv').open(encoding='utf-8-sig') as f:
    rows=list(csv.DictReader(f))[4:44]
small=v2.Resize((392,392),antialias=True)
big=v2.Resize((1176,1176),antialias=True)

def load(row, multi):
    p=root/'data/raw/aptos2019/train_images'/(row['image_id']+'.png')
    assert p.resolve().is_relative_to(root)
    t=time.perf_counter()
    with Image.open(p) as src:
        im=ImageOps.exif_transpose(src).convert('RGB')
    h=hashlib.sha256(str(im.size).encode('ascii'))
    h.update(im.tobytes())
    assert h.hexdigest()==row['pixel_sha256']
    mid=time.perf_counter()
    x=v2.PILToTensor()(im)
    _=small(x)
    if multi:
        y=big(x)
        tiles=y.reshape(3,3,392,3,392).permute(1,3,0,2,4).reshape(9,3,392,392)
        for j in range(9):
            r,c=divmod(j,3)
            assert torch.equal(tiles[j],y[:,392*r:392*(r+1),392*c:392*(c+1)])
    return mid-t,time.perf_counter()-mid

stats=[]
with ThreadPoolExecutor(4) as pool:
    load(rows[0],True)
    for multi in (False,True,True,False):
        t=time.perf_counter()
        samples=list(pool.map(lambda r:load(r,multi),rows))
        stats.append(dict(views_per_image=10 if multi else 1,images=len(rows),
                          wall_s=time.perf_counter()-t,decode_hash_worker_s=sum(x[0] for x in samples),
                          resize_check_worker_s=sum(x[1] for x in samples)))
out.write_text(json.dumps(stats,indent=2))
print(stats)
