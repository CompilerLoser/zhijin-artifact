import os,json,gc
from pathlib import Path
import numpy as np
import torch
import torch.distributed as dist
from scripts.bench_dsk_local import setup,compare
from scripts.check_dsk_lm import batches
from scripts.dsk_lm_plans import load_plans
from models.dsk_lm import DSKLM,serial_loss
from models.dsk_row import LayerPlan
from cfp.runtime.dsk_lm import forward,backward
def run():
 rank,world,c,out=setup('dsk-four-layer');assert world==4
 snap=Path(os.environ['DSK_SNAPSHOT']);packs=batches();ratios=[4,128,4,128]
 auto,raw,sources=load_plans(c,world,snap/'layer_plans/plan.json',snap/'layer_plans/hca-plan.json',ratios=ratios)
 phases=[('fixed_type_template',auto,packs)]
 checks=[];details=[]
 for phase,plans,bs in phases:
  model=DSKLM(c,bs[0]['lengths'],True,ratios=ratios);ref=DSKLM(c,bs[0]['lengths'],ratios=ratios);ref.audit_activations=True
  assert model.layer_seeds==[314,315,316,317]
  assert all(model.layers[0].p[k].data_ptr()!=model.layers[2].p[k].data_ptr() for k in model.layers[0].p)
  for core in model.layers:core.configure_local(False,'none').configure_compression('projected');core.audit_routes=True
  for core in ref.layers:core.audit_routes=True
  opt=torch.optim.AdamW(model.parameters(),lr=1e-4,eps=1e-8);ropt=torch.optim.AdamW(ref.parameters(),lr=1e-4,eps=1e-8)
  for i,b in enumerate(bs):
   lengths=b['lengths'];n=sum(lengths);block=(n+world-1)//world;lo=rank*block;hi=min(n,lo+block);tokens=torch.tensor(b['tokens'].astype(np.int64),device='cuda')
   opt.zero_grad(set_to_none=True);ropt.zero_grad(set_to_none=True);torch.cuda.reset_peak_memory_stats()
   record=forward(model,tokens[lo:hi],lengths,plans);comm=backward(model,record)
   assert comm['total_parameter_SUM_calls']==1 and comm['paired_records_remaining']==0
   assert all(x['parameter_allreduce_calls']==0 for x in comm['cores'])
   assert comm['reverse_layer_order']==[3,2,1,0]
   assert all(not record['stages'][j]['kl'].any() for j,ratio in enumerate(ratios) if ratio==128)
   logits,kl=ref(tokens,lengths);loss,ce=serial_loss(logits,kl,tokens,lengths);loss.backward()
   gl=record['loss'].detach().clone();dist.all_reduce(gl);prefix=f'{phase}-{i}-'
   compare(record['logits'],logits[lo:hi],prefix+'logits',checks);compare(gl,loss,prefix+'loss',checks)
   compare(record['kl'],kl[lo:hi],prefix+'KL',checks)
   routes=[]
   for j,(s,core,rc,ri) in enumerate(zip(record['stages'],model.layers,ref.layers,ref.activation_inputs)):
    compare(s['input'].grad,ri.grad[lo:hi],prefix+f'layer{j}-inputgrad',checks)
    ids=core.topk_ids if ratios[j]==4 else core.audit_compressed_ids;rids=rc.topk_ids if ratios[j]==4 else rc.audit_compressed_ids
    actual=ids[lo:hi] if plans[j].query=='replicated' else ids
    moe=core.route_ids[lo:hi] if plans[j].query=='replicated' else core.route_ids
    routes.append(dict(KV_mismatch=int((actual.sort(1).values!=rids[lo:hi].sort(1).values).any(1).sum()),moe_mismatch=int((moe!=rc.route_ids[lo:hi]).any(1).sum())))
   rp=dict(ref.named_parameters())
   for name,p in model.named_parameters():
    q=rp[name]
    if q.grad is None:q.grad=torch.zeros_like(q)
    compare(p.grad,q.grad,prefix+name+'-gradient',checks)
   opt.step();ropt.step()
   for name,p in model.named_parameters():compare(p,rp[name],prefix+name+'-update',checks)
   budget=model.budget(4096,world,plans,mode='training');oracle_budget=model.budget(n,world,plans,mode='validation');assert max(budget['per_rank_bound_bytes'],oracle_budget['per_rank_bound_bytes'])<min(36*1024**3,torch.cuda.get_device_properties(rank).total_memory)
   details.append(dict(phase=phase,step=i,lengths=lengths,ids=b['document_ids'],hash=b['sha256'],plans=[p.__dict__ for p in plans],communication=comm,routes=routes,peak_with_oracle=torch.cuda.max_memory_allocated(),support_domain_budget=budget,actual_validation_budget=oracle_budget))
   del record,logits,kl,loss,ce,rp;ref.activation_inputs=[]
  del model,ref,opt,ropt;gc.collect()
 passed=all(x['passed'] for x in checks) and all(not(z['KV_mismatch'] or z['moe_mismatch']) for d in details for z in d['routes'])
 result=dict(ratios=ratios,layer_seeds=[314,315,316,317],template_policy='per-layer type profiles reused, no four-layer activation recalibration',status='PASS' if passed else 'FAIL',checks=checks,details=details,plan_sources=sources,planning=raw,configuration=c)
 (out/f'rank{rank}.json').write_text(json.dumps(result,indent=2));statuses=[None]*world;dist.all_gather_object(statuses,passed)
 if rank==0:print(out,statuses,flush=True)
 dist.destroy_process_group();assert all(statuses)
if __name__=='__main__':run()
