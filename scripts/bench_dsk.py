"""Small paired runtime measurements, not final paper results.
Direct grouped unrolls the same numerical/transport kernels without Plan/record dispatch.
"""
import copy, datetime, hashlib, json, os, time
from pathlib import Path
import numpy as np
import torch
import torch.distributed as dist
from models.dsk_compress import Compressor, metadata
from cfp.runtime.executor import ExecutionPlan, forward, backward
from cfp.runtime.transport import owner,fetch,fetch_backward,gather_output,gather_backward

rank=int(os.environ['RANK']); world=int(os.environ['WORLD_SIZE']); local=int(os.environ['LOCAL_RANK'])
torch.cuda.set_device(local)
dist.init_process_group('nccl',timeout=datetime.timedelta(seconds=120),device_id=torch.device('cuda',local))
torch.backends.cuda.matmul.allow_tf32=False
root=Path(__file__).resolve().parents[1]; out=root/'runs'/('bench-'+os.environ['SLURM_JOB_ID']);out.mkdir(exist_ok=True)
data=Path('/opt/cfp-workspace/data/intro_motivation_20261027/processed/deepseek')
with np.load(data/'calibration.npz') as z:
    offsets=z['offsets']; token_array=z['tokens']
    selected=[i for i in range(len(offsets)-1) if 4<=offsets[i+1]-offsets[i]<=2048][:12]
    batches=[]
    for count in [4,7,12]:
        chosen=selected[:count];lengths=[int(offsets[i+1]-offsets[i]) for i in chosen]
        tok=np.concatenate([token_array[offsets[i]:offsets[i+1]] for i in chosen])
        t=torch.tensor(tok.astype(np.int64),device='cuda')
        x=torch.sin(t[:,None].float()*.001+torch.arange(256,device='cuda')[None]*.17)
        block=(len(tok)+world-1)//world
        batches.append((lengths,x[rank*block:min(len(tok),(rank+1)*block)].contiguous(),hashlib.sha256(tok.tobytes()).hexdigest()))

def direct_step(model,source,lengths):
    n=sum(lengths)
    pos,ends,ids,mask=metadata(lengths,source.device)
    rows=torch.where(owner(ends,n,world)==rank)[0]
    ids=ids[rows];mask=mask[rows]
    unique=torch.unique(ids[mask],sorted=True)
    inverse=torch.zeros_like(ids);inverse[mask]=torch.searchsorted(unique,ids[mask])
    values,transfer=fetch(source,unique,n)
    y=model(values,inverse,mask,pos[ends[rows]])
    flat=gather_output(y,rows,len(ends)).detach().requires_grad_(True)
    loss=.75*flat.square().mean()/world
    flat_gradient=torch.autograd.grad(loss,flat)[0]
    dy=gather_backward(flat_gradient,rows)
    grads=torch.autograd.grad(y,(values,*model.parameters()),dy)
    dx=fetch_backward(grads[0],transfer)
    for p,g in zip(model.parameters(),grads[1:]):
        g=g.contiguous();dist.all_reduce(g);p.grad=g
    return loss,dx,transfer

def plan_step(plan,model,source,lengths,i):
    record=forward(plan,model,source,lengths,i)
    loss=.75*record.flat.square().mean()/world
    grad=torch.autograd.grad(loss,record.flat)[0]
    dx=backward(record,model,grad)
    return loss,dx,record.transfer

results=[]
# Three alternating paired windows; each starts with identical initialized parameters.
for repeat in range(3):
    variants=['flat','grouped','direct_grouped'] if repeat%2==0 else ['direct_grouped','grouped','flat']
    for variant in variants:
        torch.manual_seed(812)
        model=Compressor(width=256,dim=128)
        opt=torch.optim.AdamW(model.parameters(),lr=1e-4)
        plan=ExecutionPlan('flat' if variant=='flat' else 'grouped',world)
        def step(i):
            lengths,source,_=batches[i%len(batches)]
            opt.zero_grad(set_to_none=True)
            loss,dx,transfer=direct_step(model,source,lengths) if variant=='direct_grouped' else plan_step(plan,model,source,lengths,i)
            opt.step()
            return loss,dx,transfer
        for i in range(3):step(i)
        dist.barrier();torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
        start=time.perf_counter()
        for i in range(12):loss,dx,transfer=step(i)
        torch.cuda.synchronize();elapsed=(time.perf_counter()-start)*1000/12
        metric=torch.tensor([elapsed,torch.cuda.max_memory_allocated(),torch.cuda.max_memory_reserved()],device='cuda',dtype=torch.float64)
        all_metrics=[torch.empty_like(metric) for _ in range(world)];dist.all_gather(all_metrics,metric)
        assert torch.isfinite(loss) and torch.isfinite(dx).all()
        results.append(dict(variant=variant,repeat=repeat,per_rank=[v.tolist() for v in all_metrics]))
if rank==0:
    result=dict(status='PASS',job=os.environ['SLURM_JOB_ID'],world=world,width=256,dim=128,steps_per_window=12,warmup=3,
        timing='full compression forward/backward and AdamW; metadata, host counts, communication included; CUDA synchronized at window boundaries',
        direct='unrolled same kernels and communication; not separately kernel-tuned',compile='eager; no compile or CUDA Graph',
        batches=[dict(lengths=b[0],token_sha256=b[2]) for b in batches],results=results)
    (out/'result.json').write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)
dist.destroy_process_group()
