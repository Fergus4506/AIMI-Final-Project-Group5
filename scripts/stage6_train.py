"""Stage 6 random-mask teacher distillation. Run calibration before training."""
import copy, json, time, os, argparse, math
from concurrent.futures import ThreadPoolExecutor
from importlib import metadata
import numpy as np
import torch, torchvision, timm, PIL
import torch.nn.functional as F
from stage6_cache import ROOT, OUT, digest, rows
from extract_stage4 import MODEL, SIZE

CK=ROOT/'models/retfoundgreen_statedict.pth'
WEIGHTS=ROOT/'models/stage6/run01/A1'
TARGET=OUT/'A1'
CONFIG=dict(seed=617,epochs=20,lr=5e-5,weight_decay=.01,mask=470,patches=784,batch=32,
            checkpoint='431de5dbc1bebbb32f60e2c0bcf8daa4f8bcbf06f7cb1e1dc97ec589713942e1')

def setup():
    assert CK.resolve().is_relative_to(ROOT) and digest(CK)==CONFIG['checkpoint']
    assert WEIGHTS.resolve().is_relative_to(ROOT) and TARGET.resolve().is_relative_to(OUT)
    for line in (ROOT/'docs/aptos_linear_probe/requirements-stage4.txt').read_text(encoding='utf-8-sig').splitlines():
        if '==' in line:
            name,v=line.split('==')
            assert metadata.version(name)==v, name
    modules={m.__name__:m.__file__ for m in (torch,torchvision,timm,PIL,np)}
    from pathlib import Path
    assert all(Path(p).resolve().is_relative_to(ROOT/'.venv') for p in modules.values())
    assert 'RTX 4070' in torch.cuda.get_device_name() and torch.cuda.is_bf16_supported()
    torch.set_num_threads(1)
    torch.manual_seed(CONFIG['seed'])
    model=timm.create_model(MODEL,img_size=SIZE,num_classes=0,pretrained=False)
    state=torch.load(CK,map_location='cpu',weights_only=True)
    model.load_state_dict(state.get('state_dict',state),strict=True)
    model.global_pool='avg'
    assert model.num_prefix_tokens==5 and model.patch_embed.num_patches==784
    return model.requires_grad_(False).eval().cuda(),modules

def student_forward(net,x,mask,token):
    patches=net.patch_embed(x)
    assert patches.shape[1:]==(784,384)
    patches=torch.where(mask.unsqueeze(-1),token.to(patches.dtype),patches)
    z=net.norm_pre(net.patch_drop(net._pos_embed(patches)))
    return net.norm(net.blocks(z))[:,5:]

def schedule(epoch,n):
    rng=np.random.default_rng(CONFIG['seed']+epoch)
    order=rng.permutation(n)
    masks=rng.random((n,784),dtype=np.float32)
    idx=np.argpartition(masks,469,axis=1)[:,:470]
    mask=np.zeros_like(masks,dtype=bool)
    np.put_along_axis(mask,idx,True,axis=1)
    assert (mask.sum(1)==470).all()
    return order,mask

def batches(cache,order,mask,micro):
    def fetch(k):
        ids=order[k:k+micro]
        return torch.from_numpy(cache[ids]).pin_memory(),torch.from_numpy(mask[k:k+micro]).pin_memory()
    with ThreadPoolExecutor(2) as pool:
        for start in range(0,len(order),micro*16):
            yield from pool.map(fetch,range(start,min(start+micro*16,len(order)),micro))

def save_json(p,data):
    t=p.with_suffix('.tmp')
    t.write_text(json.dumps(data,indent=2,allow_nan=False))
    os.replace(t,p)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('phase',choices=['calibrate','train'])
    parser.add_argument('micro',type=int,choices=[1,2,4,8])
    args=parser.parse_args()
    micro=args.micro
    trial=args.phase=='calibrate'
    cal=OUT/f'calibration_{micro}.json'
    if trial:
        assert not cal.exists()
    else:
        evidence=json.loads(cal.read_text())
        assert evidence['config']==CONFIG and evidence['free_min']>=2**30
        assert digest(OUT/'pool.npy')==json.loads((OUT/'cache.json').read_text())['sha256']
    data=rows()
    cache=np.load(OUT/'pool.npy',mmap_mode='r')
    assert cache.shape==(4167,3,392,392) and cache.dtype==np.uint8
    net,modules=setup()
    student=copy.deepcopy(net).requires_grad_(True).train()
    token=torch.nn.Parameter(torch.zeros(1,1,384,device='cuda'))
    params=list(student.parameters())+[token]
    opt=torch.optim.AdamW(params,lr=CONFIG['lr'],weight_decay=CONFIG['weight_decay'],fused=True)
    previous=student.blocks[-1].mlp.fc2.weight.detach().clone()
    if trial:
        # Discard the first five warmup micro-batches before measured updates.
        x=torch.from_numpy(cache[:2].copy()).cuda().float()/127.5-1
        assert x.std()>0
        with torch.no_grad():
            y=net.forward_features(x)
            pooled=net(x)
            assert y.shape==(2,789,384) and pooled.shape==(2,384) and pooled.isfinite().all()
            assert torch.allclose(y[:,5:].mean(1),pooled,atol=1e-5)
            empty=torch.zeros(2,784,device='cuda',dtype=torch.bool)
            student.eval()
            torch.testing.assert_close(student_forward(student,x,empty,token),y[:,5:])
            student.train()
    history=[]
    first=0
    if not trial:
        TARGET.mkdir(parents=True,exist_ok=True)
        WEIGHTS.mkdir(parents=True,exist_ok=True)
        resume=WEIGHTS/'resume.pt'
        if resume.exists():
            st=torch.load(resume,map_location='cpu',weights_only=True)
            assert st['config']==CONFIG and st['micro']==micro
            student.load_state_dict(st['student'])
            token.data.copy_(st['token'])
            opt.load_state_dict(st['optimizer'])
            torch.cuda.set_rng_state(st['rng'])
            history=st['history']
            first=len(history)
            del st
        assert first<20
    for epoch in range(first,1 if trial else 20):
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        t=time.perf_counter()
        warm=5 if trial else 0
        n=warm*micro+math.ceil(50*micro/32)*32 if trial else len(data)
        order,mask=schedule(epoch,n)
        free=torch.cuda.mem_get_info()[0]
        count=steps=0
        total=torch.zeros((),device='cuda')
        norms=[]
        for i,(batch,masked) in enumerate(batches(cache,order,mask,micro)):
            if not trial and i and i%128==0:
                print('epoch',epoch+1,'images',count,'seconds',round(time.perf_counter()-t,1),flush=True)
            if trial and i==warm:
                opt.zero_grad(set_to_none=True)
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                t=time.perf_counter()
            x=batch.cuda(non_blocking=True).float()/127.5-1
            m=masked.cuda(non_blocking=True)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                with torch.no_grad():
                    y=net.forward_features(x)[:,5:]
                z=student_forward(student,x,m,token)
                assert y.shape==z.shape==(len(x),784,384)
                per=F.smooth_l1_loss(z,y,reduction='none').mean(-1)
                loss=(per*m).sum()/470
            window=min(32,n-warm*micro-(count//32)*32)
            (loss/window).backward()
            if i<warm:
                continue
            count+=len(x)
            total+=loss.detach()
            if count%32==0 or count==n-warm*micro:
                norm=torch.nn.utils.clip_grad_norm_(params,float('inf'),error_if_nonfinite=True)
                norms.append(norm.item())
                opt.step()
                opt.zero_grad(set_to_none=True)
                steps+=1
                free=min(free,torch.cuda.mem_get_info()[0])
                if steps==1:
                    assert not torch.equal(previous,student.blocks[-1].mlp.fc2.weight)
                    assert all(not p.requires_grad and p.grad is None for p in net.parameters())
        torch.cuda.synchronize()
        seconds=time.perf_counter()-t
        import hashlib
        result=dict(epoch=epoch+1,images=count,steps=steps,loss=total.item()/count,grad_max=max(norms),
                    seconds=seconds,ips=count/seconds,free_min=free,allocated=torch.cuda.max_memory_allocated(),
                    reserved=torch.cuda.max_memory_reserved(),order_sha=hashlib.sha256(order.tobytes()).hexdigest(),
                    mask_sha=hashlib.sha256(mask.tobytes()).hexdigest())
        assert count==n-warm*micro and steps==math.ceil(count/32) and math.isfinite(result['loss'])
        assert all(torch.isfinite(p).all() for p in params)
        print(result,flush=True)
        if trial:
            save_json(cal,dict(**result,config=CONFIG,micro=micro,modules=modules,eta_seconds=4167*20/result['ips']))
            return
        history.append(result)
        torch.save(dict(config=CONFIG,micro=micro,history=history,student=student.state_dict(),
                        optimizer=opt.state_dict(),token=token.detach(),rng=torch.cuda.get_rng_state()),WEIGHTS/'tmp.pt')
        os.replace(WEIGHTS/'tmp.pt',resume)
        save_json(TARGET/'history.json',history)
    torch.save(student.state_dict(),WEIGHTS/'student.pth')
    save_json(TARGET/'final.json',dict(config=CONFIG,micro=micro,sha256=digest(WEIGHTS/'student.pth'),
                                       seconds=sum(r['seconds'] for r in history)))

if __name__=='__main__':
    main()
