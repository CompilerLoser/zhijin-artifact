"""Training-only diagnostic; no oracle, audit graphs or completed packets retained."""
import gc,time
from scripts.dsk_pipeline_step import paired_step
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
  opt.zero_grad(set_to_none=True)
  result=paired_step(model,stage,spmd,width,group,pair,peer,plan,packs,total_tokens,total_targets,step_id)
  peak_live=max(peak_live,result['peak_live']);loss=result['loss']
  assert not result['records'] and result['pending_packets']==result['unpaired_records']==0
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
  caveat='fixed delayed-F1 payload policy; no overlap claim; timing is prototype diagnosis, not PP speedup or fair comparison to a different SPMD width')

