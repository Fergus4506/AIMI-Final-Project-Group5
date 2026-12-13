"""Stage 4 frozen forward check on training data, never on held-out images."""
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
model = timm.create_model(MODEL, img_size=SIZE, num_classes=0, pretrained=False)
state = torch.load(ck, map_location='cpu', weights_only=True)
model.load_state_dict(state.get('state_dict', state), strict=True)
model.global_pool = 'avg'
model.requires_grad_(False).eval().cuda()
transform = v2.Compose([v2.PILToTensor(), v2.Resize(SIZE, antialias=True),
                        v2.ToDtype(torch.float32, scale=True), v2.Normalize((0.5,)*3, (0.5,)*3)])
with (base/'stage1_venv/train.csv').open(encoding='utf-8-sig') as f:
    ids = [r['image_id'] for r in csv.DictReader(f)][:440]
assert len(ids)==440
assert len(set(ids)) == len(ids)
with np.load(base/'pilot_import/stage4/aptos_reference.npz', allow_pickle=False) as data:
    idx = {key:i for i,key in enumerate(data['image_ids'].tolist())}
    reference = torch.from_numpy(data['features'][[idx[key] for key in ids]])
outputs = []
free = []
torch.set_num_threads(2)
with torch.inference_mode():
    for i in range(55):
        if i == 5:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
        batch = []
        for key in ids[8*i:8*i+8]:
            path = root / 'data/raw/aptos2019/train_images' / (key+'.png')
            assert path.resolve().is_relative_to(root)
            with Image.open(path) as im:
                batch.append(transform(ImageOps.exif_transpose(im).convert('RGB')))
        result = model(torch.stack(batch).cuda())
        assert result.shape==(8,384) and torch.isfinite(result).all()
        outputs.append(result.cpu())
        free.append(torch.cuda.mem_get_info()[0])
torch.cuda.synchronize()
seconds = time.perf_counter()-start
cosine = torch.nn.functional.cosine_similarity(torch.cat(outputs),reference).min().item()
assert cosine > 0.999, cosine
print(json.dumps(dict(mode='frozen_forward_only', batch=8, images=400, seconds=seconds,
                      warmup=40, compared=len(ids), min_free_sampled=min(free),
                      gpu=torch.cuda.get_device_name(), cuda=torch.version.cuda,
                      torch=torch.__version__,torchvision=torchvision.__version__,
                      timm=timm.__version__,pillow=pillow_version,numpy=np.__version__,
                      images_per_second=400/seconds, min_cosine=cosine,
                      peak_allocated=torch.cuda.max_memory_allocated(),
                      peak_reserved=torch.cuda.max_memory_reserved(),free_after=torch.cuda.mem_get_info()[0])))
