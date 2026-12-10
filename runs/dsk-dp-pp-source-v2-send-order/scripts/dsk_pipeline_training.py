"""Training-only diagnostic; no oracle, audit graphs or completed packets retained."""
import gc,time
import numpy as np
import torch
import torch.distributed as dist
from cfp.runtime.dsk_pipeline import stage_forward,stage_backward,finish_stage,send_forward,receive_forward,send_backward,receive_backward,complete

def measure_training(model,opt,stage,spmd,width,group,pair,peer,plan,packs,total_tokens,total_targets,bound,warmup=2,measurement_steps=12,window_steps=4):
 assert warmup>=1 and measurement_steps>0 and window_steps>0 and measurement_steps%window_steps==0
 first_step_seconds=None
 peak_live=0
 bucket=None
 def step(step_id):
  nonlocal peak_live,bucket
  opt.zero_grad(set_to_none=True);loss=torch.zeros((),device='cuda')
  if stage==0:
   records={};packets={}
   for micro,b in enumerate(packs):
    n=sum(b['lengths']);block=(n+width-1)//width;lo=spmd*block;hi=min(n,lo+block)
    tokens=torch.tensor(b['tokens'][lo:hi].astype(np.int64),device='cuda')
    rec=stage_forward(model,stage,tokens,b['lengths'],plan,group,(step_id,micro),total_tokens,total_targets)
    records[micro]=rec;peak_live=max(peak_live,len(records));loss+=rec.objective.detach()
    packets[micro]=send_forward(rec,tokens,peer,pair,total_tokens,total_targets)
   del rec,tokens
   for micro in range(2):
    rec=records.pop(micro);gradient=receive_backward(rec,peer,pair)
    stage_backward(model,rec,gradient);complete(packets.pop(micro));del rec,gradient
   assert not records and not packets
  else:
   for micro in range(2):
    tokens,lengths,activation,nt,nv=receive_forward((step_id,micro),peer,pair)
    assert (nt,nv)==(total_tokens,total_targets)
    rec=stage_forward(model,stage,tokens,lengths,plan,group,(step_id,micro),nt,nv,activation)
    peak_live=max(peak_live,1);loss+=rec.objective.detach();gradient=stage_backward(model,rec)
    complete(send_backward(rec.identity,gradient,peer,pair))
    del rec,gradient,tokens,activation
  assert model.layers[0].row_record is None
  bucket=finish_stage(model,group);opt.step()
  return loss
 for j in range(warmup):
  torch.cuda.synchronize();start=time.perf_counter();last_loss=step(100+j);torch.cuda.synchronize()
  if j==0:first_step_seconds=time.perf_counter()-start
 dist.barrier();torch.cuda.synchronize();gc.collect();torch.cuda.empty_cache()
 baseline=dict(allocated=torch.cuda.memory_allocated(),reserved=torch.cuda.memory_reserved())
 windows=[]
 for j in range(measurement_steps//window_steps):
  dist.barrier();torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();start=time.perf_counter()
  for k in range(window_steps):last_loss=step(1000+j*window_steps+k)
  torch.cuda.synchronize();local_ms=(time.perf_counter()-start)*1000/window_steps
  peak_a=torch.cuda.max_memory_allocated();peak_r=torch.cuda.max_memory_reserved()
  elapsed=torch.tensor(local_ms,device='cuda');dist.all_reduce(elapsed,op=dist.ReduceOp.MAX)
  windows.append(dict(optimizer_steps=window_steps,end_allocated=torch.cuda.memory_allocated(),local_complete_step_ms=local_ms,max_rank_complete_step_ms=float(elapsed),peak_allocated=peak_a,peak_reserved=peak_r))
 dist.all_reduce(last_loss)
 return dict(warmup_steps=warmup,measurement_steps=measurement_steps,first_warmup_step_seconds=first_step_seconds,peak_live_records=peak_live,stage_bucket=bucket,completed_records_and_packets=0,windows=windows,baseline_after_warmup=baseline,stage_training_bound_bytes=bound,
  final_global_loss=float(last_loss),peak_within_bound=all(w['peak_allocated']<=bound for w in windows),
  scope='oracle model/optimizer and completed validation references released; each completed training invocation and packet released before optimizer; full two-microbatch forward/backward/stage SUM/AdamW',
  caveat='unbatched P2P protocol retained; timing is prototype diagnosis, not PP speedup or fair comparison to a different SPMD width')

