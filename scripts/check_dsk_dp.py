import os,json,socket,datetime,gc
from pathlib import Path
import numpy as np
import torch
import torch.distributed as dist
from torch.nn import functional as F
from scripts.bench_dsk_local import setup,compare
from scripts.dsk_pipeline_inputs import load_pair
from models.dsk_lm import DSKLM
from models.dsk_row import LayerPlan,reduce_gradients
from cfp.configuration import identity
from cfp.runtime.dsk_lm import forward,backward

def run():
 # Bound all NCCL groups without changing shared setup defaults.
 original=dist.init_process_group
 def init(*a,**kw):
  kw['timeout']=datetime.timedelta(seconds=60);return original(*a,**kw)
 dist.init_process_group=init
 rank,world,c,out=setup('dsk-dp');assert world==8
 groups=[dist.new_group(list(range(i*4,(i+1)*4)),timeout=datetime.timedelta(seconds=60)) for i in range(2)]
 lanes=[dist.new_group([i,i+4],timeout=datetime.timedelta(seconds=60)) for i in range(4)]
 dp=rank//4;spmd=rank%4;group=groups[dp];lane=lanes[spmd]
 mapping=[None]*8;dist.all_gather_object(mapping,dict(rank=rank,dp=dp,spmd=spmd,host=socket.gethostname()))
 assert all(len({m['host'] for m in mapping if m['dp']==d})==1 for d in range(2))
 assert mapping[0]['host']!=mapping[4]['host']
 (out/f'rank{rank}-start.json').write_text(json.dumps(mapping,indent=2))
 pairs=[load_pair('complete_640_1082'),load_pair('default4096_pair')]
 snapshot=Path(os.environ['DSK_SNAPSHOT']);selected=[json.load(open(snapshot/'layer_plans'/n))['full'] for n in ['plan.json','hca-plan.json']]
 model=DSKLM(c,pairs[0][dp]['lengths'],True,ratios=[4,128]);ref=DSKLM(c,pairs[0][dp]['lengths'],ratios=[4,128]);ref.audit_activations=True
 for core in model.layers:core.configure_local(False,'none').configure_compression('projected');core.audit_routes=True
 for core in ref.layers:core.audit_routes=True
 plans=[]
 for i,p in enumerate(selected):
  assert p['selected']['world']==4 and p['ratio']==[4,128][i]
  assert all(p['identity'][k]==v for k,v in identity(model.layers[i].c,4).items())
  plans.append(LayerPlan(**p['selected']))
 opt=torch.optim.AdamW(model.parameters(),lr=1e-4,eps=1e-8);ropt=torch.optim.AdamW(ref.parameters(),lr=1e-4,eps=1e-8)
 checks=[];steps=[]
 for step,packs in enumerate(pairs):
  nt=sum(sum(b['lengths']) for b in packs);nv=nt-sum(len(b['lengths']) for b in packs)
  assert (nt,nv)==[(1722,1718),(7843,7837)][step]
  b=packs[dp];lengths=b['lengths'];n=sum(lengths);block=(n+3)//4;lo=spmd*block;hi=min(n,lo+block)
  tokens=torch.tensor(b['tokens'][lo:hi].astype(np.int64),device='cuda')
  opt.zero_grad(set_to_none=True);ropt.zero_grad(set_to_none=True);torch.cuda.reset_peak_memory_stats()
  record=forward(model,tokens,lengths,plans,group=group,target_denominator=nv,token_denominator=nt)
  comm=backward(model,record)
  reduce_gradients(model.parameters(),'bucket',group=lane)
  loss=record['loss'].detach().clone();dist.all_reduce(loss)
  assert not record['stages'][1]['kl'].any()
  serial_total=0.;routes=[]
  for replica,pack in enumerate(packs):
   full=torch.tensor(pack['tokens'].astype(np.int64),device='cuda');lens=pack['lengths'];size=len(full)
   logits,kl=ref(full,lens)
   valid=torch.ones(size,device='cuda',dtype=torch.bool);valid[torch.tensor(lens,device='cuda').cumsum(0)-1]=False
   ids=torch.where(valid)[0]
   objective=F.cross_entropy(logits[valid],full[ids+1],reduction='sum')/nv+kl.sum()/nt
   objective.backward();serial_total+=float(objective.detach())
   if replica==dp:
    compare(record['logits'],logits[lo:hi],f's{step}-logits',checks)
    compare(record['kl'],kl[lo:hi],f's{step}-KL',checks)
    for i,(s,core,rcore,ri) in enumerate(zip(record['stages'],model.layers,ref.layers,ref.activation_inputs)):
     compare(s['input'].grad,ri.grad[lo:hi],f's{step}-layer{i}-input-grad',checks)
     a=core.topk_ids if i==0 else core.audit_compressed_ids;z=rcore.topk_ids if i==0 else rcore.audit_compressed_ids
     routes.append(dict(layer=i,KV_mismatch=int((a.sort(1).values!=z[lo:hi].sort(1).values).any(1).sum()),moe_mismatch=int((core.route_ids!=rcore.route_ids[lo:hi]).any(1).sum())))
   del logits,kl,objective;ref.activation_inputs=[]
  compare(loss,loss.new_tensor(serial_total),f's{step}-global-loss',checks)
  rp=dict(ref.named_parameters())
  for name,p in model.named_parameters():
   q=rp[name]
   if q.grad is None:q.grad=torch.zeros_like(q)
   compare(p.grad,q.grad,f's{step}-{name}-grad',checks)
  opt.step();ropt.step()
  for name,p in model.named_parameters():compare(p,rp[name],f's{step}-{name}-update',checks)
  steps.append(dict(step=step,global_tokens=nt,global_targets=nv,local_lengths=lengths,input_ids=[p['document_ids'] for p in packs],input_hashes=[p['sha256'] for p in packs],loss=float(loss),serial_loss=serial_total,routes=routes,communication=comm,parameter_reduction=dict(order=['SPMD SUM','DP lane SUM'],spmd_ranks=dist.get_process_group_ranks(group),dp_ranks=dist.get_process_group_ranks(lane),bucket_bytes=sum(p.numel()*4 for p in model.parameters()),buckets_per_rank=2,averaging=False),peak_allocated_with_oracle=torch.cuda.max_memory_allocated(),memory_bound=model.budget(max(sum(p['lengths']) for p in packs),4)))
  del record;gc.collect()
 passed=all(x['passed'] for x in checks) and all(not (r['KV_mismatch'] or r['moe_mismatch']) for s in steps for r in s['routes'])
 result=dict(status='PASS' if passed else 'FAIL',checks=checks,steps=steps,mapping=mapping,plans=selected,configuration=c,scope='fixed DP2 x SPMD4, no PP, two independent AdamW steps; global CE/KL normalization',source=str(snapshot))
 (out/f'rank{rank}.json').write_text(json.dumps(result,indent=2));statuses=[None]*8;dist.all_gather_object(statuses,result['status'])
 if rank==0:print(out,statuses,flush=True)
 dist.destroy_process_group();assert all(x=='PASS' for x in statuses)
if __name__=='__main__':run()
