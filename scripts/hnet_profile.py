"""A few actual local blocks and row protocols for the H-Net core adapter."""
import time,json,subprocess
import torch
import torch.distributed as dist
from models.hnet_reference import HNetCore,ema_scan
from cfp.runtime.transport import fetch,fetch_backward,gather_output
from workloads.hnet.load import load_setting


def select_plan(root,out,world):
    def measure(fn):
        fn();dist.barrier();torch.cuda.synchronize();start=time.perf_counter()
        for _ in range(2):fn()
        torch.cuda.synchronize();v=torch.tensor((time.perf_counter()-start)*1000/2,device='cuda');dist.all_reduce(v,op=dist.ReduceOp.MAX)
        return v.item()
    rank=dist.get_rank();torch.manual_seed(710);model=HNetCore().cuda()
    profile=dict(identity=dict(world=world,width=16,heads=2,precision='float32',kernel=model.ema_kernel_identity))
    for role in ['latent','ema']:
        points=[]
        for n in [32,128,512]:
            x=torch.randn(n,16,device='cuda',requires_grad=True);p=torch.full((n,),.7,device='cuda',requires_grad=True)
            def fn():
                y=model.latent(x,[n]) if role=='latent' else model.scan(x,p,[n])
                torch.autograd.grad(y,(x,*model.latent.parameters()) if role=='latent' else (x,p),torch.ones_like(y))
            points.append(dict(rows=n,ms=measure(fn)))
        profile[role]=points
    for width in [16,1]:
        points=[]
        for n in [0,1024]:
            total=max(64,n);src=torch.randn(total//world,width,device='cuda');ids=torch.arange(n,device='cuda')
            def fn():
                v,r=fetch(src,ids,total);fetch_backward(torch.ones_like(v),r)
            points.append(dict(rows=n*(world-1)/world,ms=measure(fn)))
        profile['fetch'+str(width)]=points
    batch=load_setting(root/'workloads/hnet/settings.json','calibration_4096')
    ids=torch.tensor(batch['tokens'].astype('int64'),device='cuda').float();freq=torch.arange(1,17,device='cuda').float();samples=[]
    for i in range(2):
        x=torch.sin((ids[:,None]+1)*freq[None,:]*(.13+i*.017))+.2*torch.cos((ids[:,None]+1)*freq[None,:]*.071)
        with torch.no_grad():_,mask,_=model.route(x,batch['lengths'].tolist())
        samples.append(dict(lengths=batch['lengths'].tolist(),selected_ids=torch.where(mask)[0].tolist(),counts=[int(v.sum()) for v in mask.split(batch['lengths'].tolist())]))
    n=len(ids);block=(n+world-1)//world;rows=torch.arange(rank*block,min((rank+1)*block,n),device='cuda')
    profile['membership_ms']=measure(lambda:gather_output(mask[rows,None].float(),rows,n))
    if rank==0:
        request=dict(world=world,kernel_identity=model.ema_kernel_identity,profile=profile,samples=samples,parameter_elements=sum(p.numel() for p in model.parameters()),
            domain=dict(max_tokens=5000,max_documents=16,budget_bytes=4*1024**3),calibration_document_ids=batch['document_ids'])
        (out/'request.json').write_text(json.dumps(request,indent=2))
        subprocess.run(['/opt/cfp-workspace/envs/cfp-reference/bin/python','-m','cfp.hnet_planner',str(out/'request.json'),str(out/'plan.json')],check=True,cwd=root)
    dist.barrier()
    return json.load(open(out/'plan.json'))
