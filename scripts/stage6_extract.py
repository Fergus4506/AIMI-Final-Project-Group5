"""Full-image frozen embeddings for Stage 6 downstream LP."""
import csv, json, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import torch
from stage6_cache import BASE, OUT, digest, rows, decode
from stage6_train import setup, TARGET, WEIGHTS, save_json

def main():
    net,_=setup()
    start=time.perf_counter()
    ck=WEIGHTS/'student.pth'
    assert digest(ck)==json.loads((TARGET/'final.json').read_text())['sha256']
    net.load_state_dict(torch.load(ck,map_location='cpu',weights_only=True),strict=True)
    assert digest(OUT/'pool.npy')==json.loads((OUT/'cache.json').read_text())['sha256']
    cache=np.load(OUT/'pool.npy',mmap_mode='r')
    train=rows()[:2383]
    v=BASE/'stage1_venv/validation.csv'
    audit=json.loads((v.parent/'audit.json').read_text())
    train_csv=v.with_name('train.csv')
    assert digest(train_csv)==audit['manifests'][train_csv.name]['sha256']
    with train_csv.open(encoding='utf-8-sig') as f:
        assert [(r['image_id'],r['pixel_sha256']) for r in csv.DictReader(f)]==[
            (r['image_id'],r['pixel_sha256']) for r in train]
    assert digest(v)==audit['manifests'][v.name]['sha256']
    with v.open(encoding='utf-8-sig') as f:
        valid=[dict(image_id=r['image_id'],pixel_sha256=r['pixel_sha256'],source='train_images')
               for r in csv.DictReader(f)]
    ids=[r['image_id'] for r in train+valid]
    assert len(set(ids))==len(ids)==2804
    output=TARGET/'features.npz'
    assert not output.exists()
    torch.cuda.reset_peak_memory_stats()
    results=[]
    def load(i):
        return cache[i] if i<2383 else decode(valid[i-2383])
    with torch.inference_mode(),ThreadPoolExecutor(2) as workers:
        for i in range(0,len(ids),8):
            a=np.stack(list(workers.map(load,range(i,min(i+8,len(ids))))))
            x=torch.from_numpy(a).cuda().float().div_(255).sub_(.5).div_(.5)
            y=net(x)
            assert y.shape==(len(x),384) and y.isfinite().all()
            results.append(y.cpu().numpy())
            if i%400==0: print(i,time.perf_counter()-start,flush=True)
    np.savez(output,features=np.concatenate(results),image_ids=np.array(ids))
    info=dict(seconds=time.perf_counter()-start,peak=torch.cuda.max_memory_allocated(),
              reserved=torch.cuda.max_memory_reserved(),sha256=digest(output))
    save_json(TARGET/'extract.json',info)
    print(info)

if __name__=='__main__':
    main()
