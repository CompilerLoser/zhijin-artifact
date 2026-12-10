"""Projected full-layer candidate check, independent calibration and small diagnostics."""
import os,json,time,copy
from pathlib import Path
import numpy as np
import torch
import torch.distributed as dist
from scripts.bench_dsk_local import setup,compare,maximum_ms,ROOT
from scripts.check_dsk_lm import batches
from scripts.dsk_projected_profile import calibrate
from models.dsk_row import RowLayer,LayerPlan
from models.dsk_layer import ReferenceLayer

def run():
 rank,world,c,out=setup('dsk-projected');assert world==4
 snapshot=Path(os.environ['DSK_SNAPSHOT']);packs=batches()
 probe=RowLayer(c,packs[0]['lengths'],'O',device='cuda').initialize(314).configure_local(False,'bucket').configure_compression('projected')
 t=time.perf_counter();planning=calibrate(probe,ROOT,out,snapshot,world);calibration_seconds=time.perf_counter()-t;del probe
 checks=[];details=[]
 phases=[('mixed', [LayerPlan('row','feature','grouped',world),LayerPlan('row','flat','feature',world)]),
         ('auto',[LayerPlan(**planning['full']['selected'])]*2)]
 for phase,plans in phases:
  model=RowLayer(c,packs[0]['lengths'],'O',device='cuda').initialize(314).configure_local(False,'bucket').configure_compression('projected')
  reference=ReferenceLayer(c,packs[0]['lengths'],'O',device='cuda').initialize(314)
  model.audit_routes=True;reference.audit_routes=True
  opt=torch.optim.AdamW(model.parameters(),lr=1e-4,eps=1e-8);ropt=torch.optim.AdamW(reference.parameters(),lr=1e-4,eps=1e-8)
  for i,(b,plan) in enumerate(zip(packs,plans)):
   lengths=b['lengths'];n=sum(lengths);block=(n+world-1)//world;lo=rank*block;hi=min(n,lo+block)
   torch.manual_seed(71+i);full=torch.randn(n,c['hc_mult'],c['width'],device='cuda')*.1
   x=full[lo:hi].clone().requires_grad_();rx=full.clone().requires_grad_()
   tokens=torch.tensor(b['tokens'].astype(np.int64),device='cuda');starts=torch.zeros(n,device='cuda',dtype=torch.bool)
   starts[torch.tensor(np.cumsum([0]+lengths[:-1]),device='cuda')]=True
   cot=torch.cos(torch.arange(full.numel(),device='cuda').reshape_as(full)*.037)
   opt.zero_grad(set_to_none=True);ropt.zero_grad(set_to_none=True)
   y,kl=model.execute(x,tokens[lo:hi],lengths,plan)
   model.execute_backward((y*cot[lo:hi]).sum()/full.numel()+kl.sum()/n)
   reference.bind_lengths(lengths);ry,rkl=reference(rx,tokens,starts);((ry*cot).mean()+rkl.mean()).backward()
   prefix=f'{phase}-b{i}-'
   compare(y,ry[lo:hi],prefix+'output',checks);compare(kl,rkl[lo:hi],prefix+'KL',checks);compare(x.grad,rx.grad[lo:hi],prefix+'input-gradient',checks)
   nearzero=[]
   for name,p in model.p.items():
    q=reference.p[name];compare(p.grad,q.grad,prefix+name+'-gradient',checks)
    mask=(p.grad.abs()<1e-7)&(q.grad.abs()<1e-7)
    if mask.any():nearzero.append(dict(name=name,elements=int(mask.sum()),max_difference=float((p.grad[mask]-q.grad[mask]).abs().max())))
   opt.step();ropt.step()
   for name,p in model.p.items():compare(p,reference.p[name],prefix+name+'-update',checks)
   route=dict(topk_mismatch=int((model.topk_ids.sort(1).values!=reference.topk_ids[lo:hi].sort(1).values).any(1).sum()),moe_mismatch=int((model.route_ids!=reference.route_ids[lo:hi]).any(1).sum()))
   details.append(dict(phase=phase,invocation=i,lengths=lengths,document_ids=b['document_ids'],sha256=b['sha256'],plan=plan.__dict__,
    routes=route,communication=model.communication,nearzero=nearzero,parameter_groups=len(model.p)))
   del y,ry,kl,rkl,x,rx
  del model,reference,opt,ropt
 passed=all(x['passed'] for x in checks) and all(not(d['routes']['topk_mismatch'] or d['routes']['moe_mismatch']) for d in details)
 (out/f'check-rank{rank}.json').write_text(json.dumps(dict(status='PASS' if passed else 'FAIL',checks=checks,details=details),indent=2))
 statuses=[None]*world;dist.all_gather_object(statuses,passed);assert all(statuses),'Full error data retained'
 # Few matched-policy full-layer steps; not a performance matrix.
 timings=[]
 for label,plan in [('flat_only',LayerPlan(**planning['flat_only']['selected'])),('full',LayerPlan(**planning['full']['selected'])),('manual_feature',LayerPlan('row','feature','feature',world))]:
  model=RowLayer(c,lengths,'O',device='cuda').initialize(314).configure_local(False,'bucket').configure_compression('projected')
  opt=torch.optim.AdamW(model.parameters(),lr=1e-4,eps=1e-8);windows=[]
  torch.cuda.reset_peak_memory_stats()
  for j in range(4):
   x=full[lo:hi].clone().requires_grad_();opt.zero_grad(set_to_none=True)
   dist.barrier();torch.cuda.synchronize();start=time.perf_counter()
   y,kl=model.execute(x,tokens[lo:hi],lengths,plan);model.execute_backward((y*cot[lo:hi]).sum()/full.numel()+kl.sum()/n);opt.step()
   ms=maximum_ms(start)
   if j:windows.append(ms)
   del x,y,kl
  timings.append(dict(label=label,plan=plan.__dict__,step_ms=windows,peak_allocated=torch.cuda.max_memory_allocated(),communication=model.communication))
  del model,opt
 result=dict(status='PASS',world=world,configuration=c,planning=planning,calibration_seconds=calibration_seconds,checks=checks,details=details,timings=timings,
  snapshot=str(snapshot),scope='row-query complete decoder, shared projected policy, real Feature computation/transport, not LM/PP or replicated-query planning')
 (out/f'rank{rank}.json').write_text(json.dumps(result,indent=2))
 if rank==0:print('PASS projected full layer',out,flush=True)
 dist.destroy_process_group()
if __name__=='__main__':run()

