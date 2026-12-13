"""Audit Stage 4 with Windows GDI+ and root .venv NumPy. No test predictions."""
import csv, ctypes as c, hashlib, json, struct, sys, time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from collections import Counter
from itertools import combinations
import numpy as np

root = Path(__file__).resolve().parents[1]
assert root == Path.cwd() and Path(sys.prefix).resolve() == root / '.venv'
base = root / 'artifacts/aptos_lp'
pilot = base / 'pilot_import'
split = base / 'stage1_venv'
aptos = root / 'data/raw/aptos2019'
out = base / 'stage4/pool' / sys.argv[1]
assert out.resolve().parent == base / 'stage4/pool'
out.mkdir(parents=True, exist_ok=False)
start = time.perf_counter()

def rows(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))

def write(name, data, keys):
    with (out/name).open('w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction='ignore')
        w.writeheader()
        w.writerows(data)

def size(path):
    assert path.resolve().is_relative_to(root)
    with path.open('rb') as f:
        header = f.read(29)
    assert header[1:4] == b'PNG' and header[12:16] == b'IHDR'
    return struct.unpack('>II',header[16:24])

g = c.WinDLL('gdiplus')
token = c.c_void_p()
startup = (c.c_uint32 * 6)(1)
def check(code):
    if code:
        raise RuntimeError(f'GDI+ status {code}')
check(g.GdiplusStartup(c.byref(token),startup,None))

def decode(path):
    w,h = size(path)
    # Only accept opaque 8-bit RGB PNG without orientation metadata.
    raw = path.read_bytes()
    assert raw[24:29] == bytes([8,2,0,0,0]) and b'eXIf' not in raw
    bitmap = c.c_void_p()
    check(g.GdipCreateBitmapFromFile(str(path),c.byref(bitmap)))
    try:
        stride = (3*w+3)&~3
        buf = np.empty((h,stride),dtype=np.uint8)
        class Data(c.Structure):
            _fields_ = [('width',c.c_uint),('height',c.c_uint),('stride',c.c_int),
                        ('fmt',c.c_int),('pixels',c.c_void_p),('reserved',c.c_size_t)]
        data = Data(w,h,stride,0x21808,buf.ctypes.data,0)
        check(g.GdipBitmapLockBits(bitmap,(c.c_int*4)(0,0,w,h),5,0x21808,c.byref(data)))
        check(g.GdipBitmapUnlockBits(bitmap,c.byref(data)))
        digest = hashlib.sha256(str((w,h)).encode('ascii'))
        digest.update(np.ascontiguousarray(buf[:,:w*3].reshape(h,w,3)[:,:,::-1]))
        return dict(image_id=path.stem,pixel_sha256=digest.hexdigest(),source=path.parent.name,width=w,height=h)
    finally:
        g.GdipDisposeImage(bitmap)

parts = {k:rows(split/(k+'.csv')) for k in ('train','validation','test')}
parts['idrid'] = rows(pilot/'stage3/idrid_test.csv')
audit = json.loads((pilot/'stage4/audit.json').read_text())
for name, info in audit['splits'].items():
    manifest = pilot/'stage3'/(name+'.csv')
    cache = pilot/'stage4'/info['filename']
    assert hashlib.sha256(manifest.read_bytes()).hexdigest()==info['manifest_sha256']
    assert hashlib.sha256(cache.read_bytes()).hexdigest()==info['feature_sha256']
    with np.load(cache,allow_pickle=False) as d:
        assert d['image_ids'].tolist()==[x['image_id'] for x in rows(manifest)]
        assert list(d['features'].shape)==info['shape']
train = parts['train']
for r in train[::240]:
    assert decode(aptos/'train_images'/(r['image_id']+'.png'))['pixel_sha256']==r['pixel_sha256']
print('10 training RGB hash checks passed',flush=True)
keys = ['image_id','pixel_sha256','source','width','height']
with ThreadPoolExecutor(5) as pool:
    paths = sorted((aptos/'test_images').glob('*.png'))
    assert len(paths)==1928
    extra = list(pool.map(decode,paths))
    print('unlabeled RGB hashes complete',flush=True)
    for k in ('train','validation','test'):
        for r,wh in zip(parts[k],pool.map(size,[aptos/'train_images'/(x['image_id']+'.png') for x in parts[k]])):
            r.update(source='train_images',width=wh[0],height=wh[1])
g.GdiplusShutdown(token)
stats = {}
for k,rr in parts.items():
    stats[k] = dict(count=len(rr), grades=sorted(Counter(x['grade'] for x in rr).items()))
    if k!='idrid':
        stats[k]['short_side_min_median_max'] = np.percentile([min(r['width'],r['height']) for r in rr],[0,50,100]).tolist()
    write(k+'.csv',rr,keys+['grade'])
seen = {f:{r[f] for rr in parts.values() for r in rr} for f in keys[:2]}
keep,drop=[],[]
for r in extra:
    conflict = [f for f in seen if r[f] in seen[f]]
    if conflict:
        drop.append(dict(r,reason='+'.join(conflict)))
    else:
        keep.append(r)
        for f in seen:
            seen[f].add(r[f])
parts['pool']=train+keep
write('pool.csv',parts['pool'],keys)
write('excluded.csv',drop,keys+['reason'])
overlap = {}
for a,b in combinations(parts,2):
    for f in seen:
        x,y = [{r[f] for r in parts[k]} for k in (a,b)]
        assert len(x)==len(parts[a]) and len(y)==len(parts[b])
        count=len(x&y)
        overlap[a+'_'+b+'_'+f]=count
        assert count==(len(train) if (a,b)==('train','pool') else 0)
report=dict(splits=stats,overlap=overlap,extra_kept=len(keep),excluded=len(drop),pool=len(parts['pool']),seconds=time.perf_counter()-start)
(out/'audit.json').write_text(json.dumps(report,indent=2))
print(report)
