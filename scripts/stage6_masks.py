"""Visual gate for green-channel contrast proposals, no grading data."""
import sys, json
from PIL import Image, ImageDraw
import torch
import torch.nn.functional as F
import numpy as np
from stage6_cache import OUT, rows, digest

def guided(x):
    g=x[1].float().cuda()
    pad=F.pad(g[None,None],(12,)*4,mode='reflect')[0,0]
    bg=torch.cat([pad[i:i+38].unfold(0,25,1).unfold(1,25,1).flatten(2).median(2).values
                  for i in range(0,392,14)])
    valid=(bg>16)&(g>8)&(x[0].cuda()>25)
    delta=(g-bg).abs()
    top=int(F.avg_pool2d(bg[None],51,1,25).argmax())
    y,z=torch.meshgrid(torch.arange(392,device=g.device),torch.arange(392,device=g.device),indexing='ij')
    clean=(y-top//392)**2+(z-top%392)**2>38**2
    inner=F.max_pool2d((~valid).float()[None],31,1,15)[0]==0
    inner &= (y>14)&(z>14)&(y<377)&(z<377)&clean
    def pool(t):
        return F.avg_pool2d(t.float()[None],14,14).flatten()
    s=pool(delta*valid)
    ok=pool(inner)>.95
    refined=pool(delta*inner)*ok
    return s.cpu(),refined.cpu(),ok.cpu()

def weights(score,ok):
    if ok.sum()<20:
        return torch.ones(784)/784
    z=score/(score[ok].std().clamp_min(1))
    return .5/784+.5*torch.softmax(z.masked_fill(~ok,-torch.inf),0)

def preview(a,indices):
    sheet=Image.new('RGB',(5*196,23+len(indices)*196),'white')
    d=ImageDraw.Draw(sheet)
    for j,t in enumerate(['Pool image','Top 12: raw','Top 12: restricted','A1 random','A2 proposal']):
        d.text((j*196+6,4),t,fill='black')
    stats=[]
    for n,i in enumerate(indices):
        x=torch.from_numpy(a[i].copy())
        assert x.max()>0
        s,r,ok=guided(x)
        p=weights(r,ok)
        gen=torch.Generator().manual_seed(617+i)
        u=torch.rand(784,generator=gen).clamp_min(1e-8)
        orig=Image.fromarray(x.permute(1,2,0).numpy()).resize((196,196))
        stats.append(dict(index=i,eligible=int(ok.sum()),raw_ineligible=int((~ok[s.topk(12).indices]).sum())))
        for j,ix in enumerate([[],s.topk(12).indices,r.topk(12).indices,u.topk(470).indices,(u.log()/p).topk(470).indices]):
            im=orig.copy()
            draw=ImageDraw.Draw(im)
            for k in ix:
                y,z=divmod(int(k),28)
                draw.rectangle((z*7,y*7,z*7+6,y*7+6),outline='cyan' if j<3 else None,fill=None if j<3 else '#25324a')
            sheet.paste(im,(j*196,23+n*196))
    sheet.save(OUT/'preview.png')
    (OUT/'preview.json').write_text(json.dumps(stats,indent=2))
    print(stats)

if __name__=='__main__':
    rows()
    a=np.load(OUT/'pool.npy',mmap_mode='r')
    if sys.argv[1]=='preview':
        preview(a,[3,12,23,35,47,55,68,79,88,99])
    elif sys.argv[1]=='full':
        assert digest(OUT/'pool.npy')==json.loads((OUT/'cache.json').read_text())['sha256']
        assert not (OUT/'weights.npy').exists()
        result=[]
        for i,x in enumerate(a):
            _,s,ok=guided(torch.from_numpy(x.copy()))
            result.append(weights(s,ok))
            if i%500==0: print(i,flush=True)
        np.save(OUT/'weights.npy',torch.stack(result).numpy())
