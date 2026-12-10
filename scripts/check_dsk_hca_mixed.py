"""HCA core and mixed[4,128] LM; eager true math, bounded 4GPU check."""
import os,json,time
from pathlib import Path
import numpy as np
import torch
import torch.distributed as dist
from scripts.bench_dsk_local import setup,compare,ROOT
from scripts.check_dsk_lm import batches
from scripts.dsk_projected_profile import calibrate
from scripts.dsk_hca_profile import calibrate_hca
from models.dsk_row import RowLayer,LayerPlan
from models.dsk_hca import HCARowLayer,HCAReference
from models.dsk_lm import DSKLM,serial_loss
from cfp.runtime.dsk_lm import forward,backward

def run():
 rank,world,c,out=setup('dsk-hca-mixed');assert world==4
 snapshot=Path(os.environ['DSK_SNAPSHOT']);packs=batches();checks=[];details=[]
 hprobe=HCARowLayer(c,packs[0]['lengths'],'O',device='cuda').initialize(314).configure_local(False,'bucket')
 hplanning=calibrate_hca(hprobe,ROOT,out,snapshot,world);del hprobe
 probe=RowLayer(c,packs[0]['lengths'],'O',device='cuda').initialize(314).configure_local(False,'bucket').configure_compression('projected')
 cplanning=calibrate(probe,ROOT,out,snapshot,world);del probe
 def params_check(model,reference,label,do_step=None):
  rp=dict(reference.named_parameters())
  for name,p in model.named_parameters():
   q=rp[name]
   if q.grad is None:q.grad=torch.zeros_like(q)
   compare(p.grad,q.grad,label+name+'-gradient',checks)
  if do_step:
   do_step[0].step();do_step[1].step()
   for name,p in model.named_parameters():compare(p,rp[name],label+name+'-update',checks)
 model=HCARowLayer(c,packs[0]['lengths'],'O',device='cuda').initialize(314).configure_local(False,'bucket')
 ref=HCAReference(c,packs[0]['lengths'],'O',device='cuda').initialize(314)
 model.audit_routes=True;ref.audit_routes=True
 opt=torch.optim.AdamW(model.parameters(),lr=1e-4,eps=1e-8);ropt=torch.optim.AdamW(ref.parameters(),lr=1e-4,eps=1e-8)
 # Force real Feature for full-core math; LM subsequently uses calibrated choice.
 plan=LayerPlan('row','feature','none',world)
 for j,b in enumerate(packs):
  lengths=b['lengths'];n=sum(lengths);block=(n+world-1)//world;lo=rank*block;hi=min(n,lo+block)
  torch.manual_seed(71+j);full=torch.randn(n,c['hc_mult'],c['width'],device='cuda')*.1
  x=full[lo:hi].clone().requires_grad_();rx=full.clone().requires_grad_();tokens=torch.tensor(b['tokens'].astype(np.int64),device='cuda')
  starts=torch.zeros(n,device='cuda',dtype=torch.bool);starts[torch.tensor(np.cumsum([0]+lengths[:-1]),device='cuda')]=True
  cot=torch.cos(torch.arange(full.numel(),device='cuda').reshape_as(full)*.037)
  opt.zero_grad(set_to_none=True);ropt.zero_grad(set_to_none=True)
  y,kl=model.execute(x,tokens[lo:hi],lengths,plan);model.execute_backward((y*cot[lo:hi]).sum()/full.numel())
  ref.bind_lengths(lengths);ry,rkl=ref(rx,tokens,starts);((ry*cot).mean()).backward()
  assert not kl.any() and not rkl.any() and not any('indexer' in name for name in model.p)
  compare(y,ry[lo:hi],f'core{j}-output',checks);compare(x.grad,rx.grad[lo:hi],f'core{j}-input-gradient',checks)
  params_check(model,ref,f'core{j}-',(opt,ropt))
  mismatch=int((model.audit_compressed_ids!=ref.audit_compressed_ids[lo:hi]).sum());assert mismatch==0
  details.append(dict(kind='HCA core',lengths=lengths,valid_blocks=[n//128 for n in lengths],plan=plan.__dict__,communication=model.communication,
    causal_KV_mismatch=mismatch,moe_mismatch=int((model.route_ids!=ref.route_ids[lo:hi]).any(1).sum())))
 # Existing complete58-token document, globally zero HCA blocks. Same parameters,
 # no optimizer change needed; zero compression gradients explicitly checked.
 short=packs[0]['tokens'][-58:];lengths=[58];n=58;block=(n+world-1)//world;lo=rank*block;hi=min(n,lo+block)
 torch.manual_seed(91);full=torch.randn(n,c['hc_mult'],c['width'],device='cuda')*.1
 x=full[lo:hi].clone().requires_grad_();rx=full.clone().requires_grad_();tokens=torch.tensor(short.astype(np.int64),device='cuda');starts=torch.zeros(n,device='cuda',dtype=torch.bool);starts[0]=True
 opt.zero_grad(set_to_none=True);ropt.zero_grad(set_to_none=True)
 y,kl=model.execute(x,tokens[lo:hi],lengths,plan);model.execute_backward(y.sum()/full.numel())
 ref.bind_lengths(lengths);ry,rkl=ref(rx,tokens,starts);ry.mean().backward()
 compare(y,ry[lo:hi],'empty-output',checks);compare(x.grad,rx.grad[lo:hi],'empty-input-gradient',checks);params_check(model,ref,'empty-')
 assert all(p.grad.count_nonzero()==0 for name,p in model.p.items() if name.startswith('attention__compress__'))
 details.append(dict(kind='globally empty HCA bank',lengths=[58],communication=model.communication))
 del model,ref,opt,ropt,x,rx,y,ry
 model=DSKLM(c,packs[0]['lengths'],True,ratios=[4,128]);ref=DSKLM(c,packs[0]['lengths'],ratios=[4,128]);ref.audit_activations=True
 for core in model.layers:core.configure_local(False,'none').configure_compression('projected');core.audit_routes=True
 for core in ref.layers:core.audit_routes=True
 plans=[LayerPlan(**cplanning['full']['selected']),LayerPlan(**hplanning['full']['selected'])]
 opt=torch.optim.AdamW(model.parameters(),lr=1e-4,eps=1e-8);ropt=torch.optim.AdamW(ref.parameters(),lr=1e-4,eps=1e-8)
 for j,b in enumerate(packs):
  lengths=b['lengths'];n=sum(lengths);block=(n+world-1)//world;lo=rank*block;hi=min(n,lo+block);tokens=torch.tensor(b['tokens'].astype(np.int64),device='cuda')
  opt.zero_grad(set_to_none=True);ropt.zero_grad(set_to_none=True);torch.cuda.reset_peak_memory_stats()
  r=forward(model,tokens[lo:hi],lengths,plans);comm=backward(model,r)
  logits,kl=ref(tokens,lengths);loss,ce=serial_loss(logits,kl,tokens,lengths);loss.backward()
  assert not r['stages'][1]['kl'].any()
  gl=r['loss'].detach().clone();dist.all_reduce(gl)
  compare(r['logits'],logits[lo:hi],f'LM{j}-logits',checks);compare(gl,loss,f'LM{j}-loss',checks)
  compare(r['kl'],kl[lo:hi],f'LM{j}-CSA-only-KL',checks)
  routes=[]
  for i,(stage,core,rcore,ri) in enumerate(zip(r['stages'],model.layers,ref.layers,ref.activation_inputs)):
   compare(stage['input'].grad,ri.grad[lo:hi],f'LM{j}-layer{i}-input-gradient',checks)
   a=core.topk_ids if i==0 else core.audit_compressed_ids;bids=rcore.topk_ids if i==0 else rcore.audit_compressed_ids
   routes.append(dict(ratio=model.ratios[i],KV_mismatch=int((a.sort(1).values!=bids[lo:hi].sort(1).values).any(1).sum()),
      moe_mismatch=int((core.route_ids!=rcore.route_ids[lo:hi]).any(1).sum())))
  params_check(model,ref,f'LM{j}-',(opt,ropt))
  details.append(dict(kind='mixed LM',ratios=model.ratios,lengths=lengths,document_ids=b['document_ids'],sha256=b['sha256'],loss=float(gl),
   routes=routes,plans=[p.__dict__ for p in plans],communication=comm,peak_allocated_including_oracle=torch.cuda.max_memory_allocated(),budget=model.budget(n,world)))
  del r,logits,kl,loss,ce;ref.activation_inputs=[]
 passed=all(x['passed'] for x in checks) and all(not(d.get('moe_mismatch',0)) for d in details) and all(not(r['KV_mismatch'] or r['moe_mismatch']) for d in details for r in d.get('routes',[]))
 result=dict(status='PASS' if passed else 'FAIL',checks=checks,details=details,CSA_plan=cplanning,HCA_plan=hplanning,snapshot=str(snapshot),
  scope='HCA complete core incl global empty-bank case, mixed CSA4/HCA128 two-layer real-vocab LM; separate per-layer plans, no global cross-layer/PP optimization',configuration=c)
 (out/f'rank{rank}.json').write_text(json.dumps(result,indent=2));status=[None]*world;dist.all_gather_object(status,result['status'])
 if rank==0:print(out,status,flush=True)
 dist.destroy_process_group();assert all(s=='PASS' for s in status),'Raw failures retained'
if __name__=='__main__':run()

