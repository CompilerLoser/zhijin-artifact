import time
import torch
import torch.distributed as dist
from models.dsk_layer import ReferenceLayer,LayerCompressor
from models.dsk_compress import metadata
from cfp.runtime.transport import fetch,fetch_backward,gather_output,gather_backward,owner

from cfp.configuration import identity

def calibrate(c,world):
    dtype=getattr(torch,c["compute_dtype"])
    def measure(fn):
        fn();dist.barrier();torch.cuda.synchronize();start=time.perf_counter()
        for _ in range(3):fn()
        torch.cuda.synchronize();v=torch.tensor((time.perf_counter()-start)*1000/3,device='cuda');dist.all_reduce(v,op=dist.ReduceOp.MAX)
        return v.item()
    profile={'identity':identity(c,world)};rank=dist.get_rank()
    for key,width,reverse in [('fetch_input',c['hc_mult']*c['width'],True),('fetch_source',c['width'],True),('fetch_window',c['head_dim'],True),('token',1,False)]:
        points=[]
        for n in [0,2048]:
            total=max(64,n);src=torch.randn(total//world,width,device='cuda',dtype=dtype if reverse else torch.float32);ids=torch.arange(n,device='cuda')
            def fn():
                v,r=fetch(src,ids,total)
                if reverse:fetch_backward(torch.ones_like(v),r)
            points.append(dict(rows=n*(world-1)/world,ms=measure(fn)))
        profile[key]=points
    for role,dim in [('attention',c['head_dim']),('indexer',c['index_dim'])]:
        points=[]
        for n in [64,512]:
            ids=torch.arange(n,device='cuda');mine=ids[owner(ids,n,world)==rank];src=torch.randn(len(mine),dim,device='cuda',dtype=torch.float32 if c.get('kv_accumulation')=='float32' else dtype)
            def fn():
                out=gather_output(src,mine,n);gather_backward(torch.ones_like(out),mine)
            points.append(dict(rows=n,ms=measure(fn)))
        profile['gather_'+role]=points
    reference=ReferenceLayer(c,[128],'O',device='cuda').initialize(95)
    for role,dim,prefix in [('attention',c['head_dim'],'attention__compress__'),('indexer',c['index_dim'],'attention__indexer__compress__')]:
        points=[];comp=LayerCompressor(reference,prefix,dim)
        for rows in [32,128]:
            pos,ends,ids,mask=metadata([rows*4],'cuda');src=torch.randn(rows*4,c['width'],device='cuda',dtype=dtype,requires_grad=True)
            def fn():
                y=comp(src,ids,mask,pos[ends]);torch.autograd.grad(y,(src,*comp.parameters()),torch.ones_like(y))
            points.append(dict(rows=rows,ms=measure(fn)))
        profile['compute_'+role]=points
    points=[]
    for n in [128,512]:
        reference.bind_lengths([n]);x=torch.randn(n,c['hc_mult'],c['width'],device='cuda',dtype=dtype,requires_grad=True)*.1;x=x.detach().requires_grad_(True)
        tokens=torch.arange(n,device='cuda')%c['vocab_size'];starts=torch.zeros(n,device='cuda',dtype=torch.bool);starts[0]=True
        def fn():
            reference.zero_grad(set_to_none=True);x.grad=None
            y,kl=reference(x,tokens,starts);(y.square().mean()+kl.mean()).backward()
        points.append(dict(rows=n,ms=measure(fn)))
    profile['reference']=points
    points=[]
    for n in [128,512]:
        reference.tokens=n
        iq=torch.randn(n,c['index_heads'],c['index_dim'],device='cuda',dtype=dtype);ik=torch.randn(n,c['index_dim'],device='cuda',dtype=dtype);g=torch.randn(n,c['index_heads'],device='cuda')
        points.append(dict(rows=n*n,ms=measure(lambda:reference.score_domain(iq,ik,g))))
    profile['score']=points
    src=torch.randn(1024,c['width'],device='cuda',dtype=dtype,requires_grad=True);ids=torch.arange(512,device='cuda')
    def local_index():
        values=src[ids];torch.autograd.grad(values,src,torch.ones_like(values))
    profile['local_index_ms']=measure(local_index)
    opt=torch.optim.AdamW(reference.parameters(),lr=1e-4)
    def common():
        for p in reference.parameters():p.grad=torch.zeros_like(p);dist.all_reduce(p.grad)
        opt.step()
    profile['common_ms']=measure(common)
    return profile
