"""Inference costs on a training batch, before validation labels are available."""
import time
import numpy as np
import torch
from stage7_audit import RUN,OUT,SRC,HEAD,read,cd,table,fusion,environment
import stage7_tokens as base
import stage64_tokens as adapt
from stage7_lp import softmax


@torch.inference_mode()
def benchmark():
    environment()
    assert not (RUN/"sealed.json").exists()
    _,_,pixels,_=base.sources(smoke=True)
    net,_=base.build_cpu()
    base.setup_cuda(net)
    rows=[]
    for arm in ("A0","A1"):
        if arm=="A0":
            weights=np.load(RUN/"lp/A0/40/17/weights.npy")[1]
            def encode():
                return net(base.image_input(pixels)).cpu().numpy()
            def classify(g):
                return softmax(np.column_stack((g,np.ones(len(g)))) @ weights)
            extra=weights.nbytes
        else:
            net.load_state_dict(torch.load(adapt.WEIGHTS/"student.pth",map_location="cpu",weights_only=True))
            d=RUN/"fit/A1/40/17"/HEAD
            with np.load(SRC/"folds/40/17"/HEAD/"train.npz") as z:
                y=z["y"]
            models=[]
            for path in read(d/"deploy.json")["checkpoints"]:
                head=cd.network(HEAD,y,17,"cuda")
                head.load_state_dict(torch.load(path,map_location="cpu",weights_only=True)["state"])
                models.append(head.eval())
            weights=np.array(read(d/"params.json")["w"])
            def encode():
                x=net.forward_features(adapt.image_input(pixels))
                return net.forward_head(x),x[:,base.PREFIX:]
            def classify(features):
                p=np.stack([m(*features).softmax(1).cpu().numpy() for m in models],1)
                return fusion._mix(p.astype(np.float64),weights)
            extra=sum(t.numel()*t.element_size() for m in models for t in m.state_dict().values())+weights.nbytes
        cache=encode()
        expected=classify(cache)
        for mode in ("cached","full"):
            times=[]
            torch.cuda.reset_peak_memory_stats()
            for i in range(55):
                torch.cuda.synchronize()
                start=time.perf_counter()
                p=classify(cache if mode=="cached" else encode())
                torch.cuda.synchronize()
                elapsed=time.perf_counter()-start
                np.testing.assert_allclose(p,expected,rtol=0,atol=1e-6)
                if i>=5:
                    times.append(elapsed*1000/len(pixels))
            rows.append(dict(branch=arm,mode=mode,batch=len(pixels),median_ms_per_image=np.median(times),
                             mean_ms_per_image=np.mean(times),backbone_parameters=sum(t.numel() for t in net.parameters()),
                             decision_tensor_bytes=extra,peak_bytes=torch.cuda.max_memory_allocated()))
            print(rows[-1])
            base.free_vram()
    table(OUT/"inference.csv",rows)


if __name__=="__main__":
    benchmark()
