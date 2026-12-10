"""A few actual local blocks and row protocols for the H-Net core adapter."""
import time,json,subprocess
import torch
import torch.distributed as dist
from models.hnet_reference import HNetCore,ema_scan
from cfp.runtime.transport import fetch,fetch_backward,gather_output
from workloads.hnet.load import load_setting


def select_plan_lm(root,out,world,model,policy):
    def measure(fn):
        fn();dist.barrier();torch.cuda.synchronize();start=time.perf_counter()
        for _ in range(2):fn()
        torch.cuda.synchronize();v=torch.tensor((time.perf_counter()-start)*1000/2,device='cuda');dist.all_reduce(v,op=dist.ReduceOp.MAX)
        return v.item()
    rank=dist.get_rank();core=model.core
    profile=dict(identity=dict(world=world,width=16,heads=2,precision='float32',kernel=core.ema_kernel_identity),local_compute_policy=policy)
    for role in ['latent','ema']:
        points=[]
        for n in [32,128,512]:
            x=torch.randn(n,16,device='cuda',requires_grad=True);p=torch.full((n,),.7,device='cuda',requires_grad=True)
            def fn():
                y=core.latent(x,[n]) if role=='latent' else core.scan(x,p,[n])
                torch.autograd.grad(y,(x,*core.latent.parameters()) if role=='latent' else (x,p),torch.ones_like(y))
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
    samples=[];calibration_ids=[]
    for setting in ['calibration_4096','calibration_2048']:
        batch=load_setting(root/'workloads/hnet/settings.json',setting);calibration_ids.extend(batch['document_ids'])
        ids=torch.tensor(batch['tokens'].astype('int64'),device='cuda')
        with torch.no_grad():
            encoded=model.encoder(model.embedding(ids),batch['lengths'].tolist())
            _,mask,_=core.route(encoded,batch['lengths'].tolist())
        samples.append(dict(lengths=batch['lengths'].tolist(),selected_ids=torch.where(mask)[0].tolist(),counts=[int(v.sum()) for v in mask.split(batch['lengths'].tolist())]))
    n=len(ids);block=(n+world-1)//world;rows=torch.arange(rank*block,min((rank+1)*block,n),device='cuda')
    profile['membership_ms']=measure(lambda:gather_output(mask[rows,None].float(),rows,n))
    if rank==0:
        request=dict(world=world,kernel_identity=core.ema_kernel_identity,profile=profile,samples=samples,parameter_elements=sum(p.numel() for p in core.parameters()),
            domain=dict(max_tokens=5000,max_documents=16,budget_bytes=4*1024**3),calibration_document_ids=calibration_ids,local_compute_policy=policy,calibration_source='actual initialized byte embedding + official Mamba encoder + Router')
        (out/'request.json').write_text(json.dumps(request,indent=2))
        subprocess.run(['/opt/cfp-workspace/envs/cfp-reference/bin/python','-m','cfp.hnet_planner',str(out/'request.json'),str(out/'plan.json')],check=True,cwd=root)
    dist.barrier()
    planning=json.load(open(out/'plan.json'));planning['local_compute_policy']=policy
    if rank==0:(out/'plan.json').write_text(json.dumps(planning,indent=2))
    return planning
