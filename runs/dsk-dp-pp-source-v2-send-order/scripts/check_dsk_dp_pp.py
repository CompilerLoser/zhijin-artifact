"""Only fixed DP2 x PP2 x SPMD2, no mesh search."""
import os,json,socket,datetime,copy,gc
from pathlib import Path
import numpy as np
import torch
import torch.distributed as dist
from torch.nn import functional as F
from scripts.bench_dsk_local import setup,compare,ROOT
from scripts.dsk_pipeline_inputs import load_pair
from scripts.dsk_projected_profile import calibrate
from scripts.dsk_hca_profile import calibrate_hca
from models.dsk_lm import DSKLM
from models.dsk_row import LayerPlan,reduce_gradients
from cfp.configuration import identity
from cfp.runtime.dsk_pipeline import stage_forward,stage_backward,finish_stage,send_forward,receive_forward,send_backward,receive_backward,complete

def run():
 original=dist.init_process_group
 def init(*a,**kw):
  kw['timeout']=datetime.timedelta(seconds=60);return original(*a,**kw)
 dist.init_process_group=init
 rank,world,c,out=setup('dsk-dp-pp');assert world==8
 def group(rs):return dist.new_group(rs,timeout=datetime.timedelta(seconds=60))
 stages=[group([i,i+1]) for i in range(0,8,2)]
 pp=[group([base+i,base+i+2]) for base in (0,4) for i in (0,1)]
 lanes=[group([i,i+4]) for i in range(4)]
 dp=rank//4;stage=rank%4//2;local=rank%2;sg=stages[rank//2];pair=pp[dp*2+local];lane=lanes[rank%4];peer=rank+2 if stage==0 else rank-2
 mapping=[None]*8;dist.all_gather_object(mapping,dict(rank=rank,dp=dp,stage=stage,spmd=local,peer=peer,host=socket.gethostname()))
 assert all(len({m['host'] for m in mapping if m['dp']==d})==1 for d in (0,1));assert mapping[0]['host']!=mapping[4]['host']
 (out/f'rank{rank}-start.json').write_text(json.dumps(mapping,indent=2))
 base=[load_pair('complete_640_1082'),load_pair('default4096_pair')]
 model=DSKLM(c,base[dp][0]['lengths'],True,ratios=[4,128]);model.layers=torch.nn.ModuleList([model.layers[stage]])
 if stage==0:
  for n in ['head','hc_head_fn','hc_head_scale','hc_head_base','norm']:delattr(model,n)
 else:del model.embedding
 core=model.layers[0];core.configure_local(False,'none').configure_compression('projected')
 snap=Path(os.environ['DSK_SNAPSHOT']);cal=out/'calibration';cal.mkdir(exist_ok=True)
 if dp==0:
  probe=copy.deepcopy(core);(calibrate if stage==0 else calibrate_hca)(probe,ROOT,cal,snap,2,group=sg);del probe
 dist.barrier()
 selected=json.load(open(cal/('plan.json' if stage==0 else 'hca-plan.json')))['full']
 assert all(selected['identity'][k]==v for k,v in identity(core.c,2).items());assert selected['ratio']==[4,128][stage]
 plan=LayerPlan(**selected['selected']);core.audit_routes=True
 ref=DSKLM(c,base[dp][0]['lengths'],ratios=[4,128]);ref.audit_activations=True
 for l in ref.layers:l.audit_routes=True
 opt=torch.optim.AdamW(model.parameters(),lr=1e-4,eps=1e-8);ropt=torch.optim.AdamW(ref.parameters(),lr=1e-4,eps=1e-8)
 nt=9565;nv=9555
 def pipeline(step,packs):
  opt.zero_grad(set_to_none=True);records={};packets={};live=set();peak=0;trace=[]
  if stage==0:
   for micro,b in enumerate(packs):
    n=sum(b['lengths']);block=(n+1)//2;lo=local*block;hi=min(n,lo+block)
    tok=torch.tensor(b['tokens'][lo:hi].astype(np.int64),device='cuda')
    r=stage_forward(model,stage,tok,b['lengths'],plan,sg,(step,micro),nt,nv)
    records[micro]=r;live.add(micro);peak=max(peak,len(live));trace.append(['F',micro,sorted(live)])
    if micro==0:packets[micro]=send_forward(r,tok,peer,pair,nt,nv)
    else:second_tokens=tok
   assert records[0].core_record is not records[1].core_record and records[0].x.shape!=records[1].x.shape and peak==2
   for micro in range(2):
    r=records[micro];dy=receive_backward(r,peer,pair);stage_backward(model,r,dy);complete(packets.pop(micro));live.remove(micro);trace.append(['B',micro,sorted(live)])
    if micro==0:packets[1]=send_forward(records[1],second_tokens,peer,pair,nt,nv)
   del dy,second_tokens
  else:
   for micro in range(2):
    tok,lens,x,a,b=receive_forward((step,micro),peer,pair);assert(a,b)==(nt,nv)
    r=stage_forward(model,stage,tok,lens,plan,sg,(step,micro),nt,nv,x);records[micro]=r;live.add(micro);peak=max(peak,len(live));trace.append(['F',micro,sorted(live)])
    dx=stage_backward(model,r);complete(send_backward(r.identity,dx,peer,pair));live.remove(micro);trace.append(['B',micro,sorted(live)])
   del dx,x
  assert not live and not packets and core.row_record is None and all(r.core_record is None for r in records.values())
  comm=finish_stage(model,sg);reduce_gradients(model.parameters(),'bucket',group=lane)
  loss=sum(r.objective.detach() for r in records.values());dist.all_reduce(loss)
  return records,loss,dict(spmd=comm,dp=dict(group_ranks=dist.get_process_group_ranks(lane),parameter_SUM_calls=1,payload_bytes=comm['payload_bytes']),order=['SPMD SUM','DP lane SUM'],averaging=False),dict(trace=trace,peak_live=peak,unpaired_records=0,pending_packets=0)
 checks=[];steps=[]
 for step in range(2):
  packs=[list(p) if step==0 else list(reversed(p)) for p in base];assert sum(sum(b['lengths']) for pairpacks in packs for b in pairpacks)==nt
  ropt.zero_grad(set_to_none=True);torch.cuda.reset_peak_memory_stats()
  records,loss,comm,lifecycle=pipeline(step,packs[dp]);serial=0.;routes=[]
  for data in range(2):
   for micro,b in enumerate(packs[data]):
    tokens=torch.tensor(b['tokens'].astype(np.int64),device='cuda');lengths=b['lengths'];n=len(tokens)
    logits,kl=ref(tokens,lengths);valid=torch.ones(n,device='cuda',dtype=torch.bool);valid[torch.tensor(lengths,device='cuda').cumsum(0)-1]=False;ids=torch.where(valid)[0]
    obj=F.cross_entropy(logits[valid],tokens[ids+1],reduction='sum')/nv+kl.sum()/nt;obj.backward();serial+=float(obj.detach())
    if data==dp:
     block=(n+1)//2;lo=local*block;hi=min(n,lo+block);rec=records[micro]
     compare(rec.x.grad,ref.activation_inputs[stage].grad[lo:hi],f's{step}-m{micro}-boundary-grad',checks)
     compare(rec.y if stage==0 else rec.logits,ref.activation_inputs[1][lo:hi] if stage==0 else logits[lo:hi],f's{step}-m{micro}-output',checks)
     rc=ref.layers[stage];refids=rc.topk_ids if stage==0 else rc.audit_compressed_ids
     routes.append(dict(micro=micro,KV_mismatch=int((rec.routes[0].sort(1).values!=refids[lo:hi].sort(1).values).any(1).sum()),moe_mismatch=int((rec.routes[1]!=rc.route_ids[lo:hi]).any(1).sum())))
    del logits,kl,obj;ref.activation_inputs=[]
  compare(loss,loss.new_tensor(serial),f's{step}-global-loss',checks)
  rp=dict(ref.named_parameters())
  for name,p in model.named_parameters():
   q=rp[name.replace('layers.0.',f'layers.{stage}.')]
   if q.grad is None:q.grad=torch.zeros_like(q)
   compare(p.grad,q.grad,f's{step}-{name}-grad',checks)
  opt.step();ropt.step()
  for name,p in model.named_parameters():compare(p,rp[name.replace('layers.0.',f'layers.{stage}.')],f's{step}-{name}-update',checks)
  steps.append(dict(step=step,loss=float(loss),serial_loss=serial,global_targets=nv,global_tokens=nt,communication=comm,lifecycle=lifecycle,routes=routes,microbatches=[dict(identity=r.identity,lengths=r.lengths,shape=list(r.x.shape),communication=r.communication) for r in records.values()],peak_allocated_with_oracle=torch.cuda.max_memory_allocated()))
  del records;gc.collect()
 passed=all(c['passed'] for c in checks) and all(not(r['KV_mismatch'] or r['moe_mismatch']) for s in steps for r in s['routes'])
 statuses=[None]*8;dist.all_gather_object(statuses,passed)
 result=dict(status='PASS' if passed else 'FAIL',checks=checks,steps=steps,mapping=mapping,plan=selected,configuration=c,source=str(snap),inputs=[[dict(lengths=b['lengths'],ids=b['document_ids'],sha256=b['sha256']) for b in p] for p in base],scope='fixed DP2 PP2 SPMD2, independent two-step AdamW, per-stage world2 calibration on DP0 reused by corresponding DP1 stage')
 (out/f'rank{rank}.json').write_text(json.dumps(result,indent=2))
 assert all(statuses),'Retained independent trajectory failure'
 # One additional full step with the same trained model after releasing oracle.
 del ref,ropt,rp,q,rc,l,refids,rec;gc.collect();torch.cuda.empty_cache();core.audit_routes=False
 for attr in ['topk_ids','route_ids','audit_compressed_ids']:
  if hasattr(core,attr):delattr(core,attr)
 records,loss,comm,lifecycle=pipeline(2,base[dp]);opt.step();del records;gc.collect();torch.cuda.synchronize()
 result['no_oracle_step']=dict(loss=float(loss),communication=comm,lifecycle=lifecycle,end_allocated=torch.cuda.memory_allocated())
 (out/f'rank{rank}.json').write_text(json.dumps(result,indent=2))
 if rank==0:print(out,statuses,flush=True)
 dist.destroy_process_group()
if __name__=='__main__':run()
