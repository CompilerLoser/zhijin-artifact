"""Conditional recipe measurements; not a completed joint planner."""
import time,statistics,json,hashlib
import numpy as np
import torch
import torch.distributed as dist
from pathlib import Path
from models.dsk_row import RowLayer,LayerPlan
from models.dsk_layer import LayerCompressor
from cfp.configuration import identity
from cfp.runtime import dsk_projected as row
from cfp.runtime import dsk_projected_replicated as replica
from cfp.runtime.transport import fetch,fetch_backward
from workloads.dsk.load import load_setting
IDENTITY='dsk-csa4-query-layout-projected-conditional-v1'
def profile(c,root,out):
 rank=dist.get_rank();world=dist.get_world_size()
 b=load_setting(root/'workloads/dsk/settings.json','calibration_controlled_short8192')
 lengths=[int(b['lengths'][i]) for i in (1,5)];tokens=np.concatenate([b['tokens'][b['offsets'][i]:b['offsets'][i+1]] for i in (1,5)])
 n=sum(lengths);block=(n+world-1)//world;lo=rank*block;hi=min(n,lo+block)
 torch.manual_seed(117);normalized=torch.randn(n,c['width'],device='cuda')*.1;full=torch.randn(n,c['hc_mult'],c['width'],device='cuda')*.1
 localtokens=torch.tensor(tokens[lo:hi].astype(np.int64),device='cuda')
 model=RowLayer(c,lengths,'O',device='cuda').initialize(314).configure_local(False,'bucket').configure_compression('projected');model.audit_routes=False
 def measure(fn):
  for _ in range(3):fn()
  samples=[]
  for _ in range(3):
   dist.barrier();torch.cuda.synchronize();start=time.perf_counter();fn();torch.cuda.synchronize()
   ms=torch.tensor((time.perf_counter()-start)*1000,device='cuda');dist.all_reduce(ms,op=dist.ReduceOp.MAX);samples.append(float(ms))
  return dict(warmup=3,samples_ms=samples,median_ms=statistics.median(samples))
 costs={}
 for query,runtime,source in [('row',row,normalized[lo:hi]),('replicated',replica,normalized)]:
  costs[query]={}
  for chain,prefix,dim in [('attention','attention__compress__',c['head_dim']),('indexer','attention__indexer__compress__',c['index_dim'])]:
   adapter=LayerCompressor(model,prefix,dim);costs[query][chain]={}
   for strategy in ['flat','grouped','feature']:
    def call():
     model.zero_grad(set_to_none=True);record=runtime.forward(adapter,source,lengths,strategy);record.flat.grad=torch.ones_like(record.flat);runtime.backward(record)
    costs[query][chain][strategy]=measure(call)
 # Shared replicated entry is paid once for query and both compression consumers.
 def entry():
  x,rec=fetch(full[lo:hi].flatten(1),torch.arange(n,device='cuda'),n)
  t,tr=fetch(localtokens[:,None].float(),torch.arange(n,device='cuda'),n)
  fetch_backward(torch.ones_like(x),rec)
 shared_entry=measure(entry)
 totals={}
 for query in ['row','replicated']:
  plan=LayerPlan(query,'feature','feature',world)
  def call():
   model.zero_grad(set_to_none=True);x=full[lo:hi].clone().requires_grad_(True)
   y,kl=model.execute(x,localtokens,lengths,plan);model.execute_backward(y.sum()/full.numel()+kl.sum()/n)
  totals[query]=measure(call)
 result=dict(identity=dict(**identity(c,world),recipe=IDENTITY),calibration=dict(lengths=lengths,ids=[b['document_ids'][i] for i in (1,5)],activation='seed117 synthetic normalized input, real complete-document indices'),compression_local_factors=costs,shared_replicated_entry=shared_entry,full_layer_feature_feature_fwd_vjp_bucket=totals,
  source_hashes={str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [root/'models/dsk_row.py',root/'cfp/runtime/dsk_projected_replicated.py']},
  factor_interface=dict(x=['query layout','attention compression','indexer compression'],z='query-layout x compression-strategy conditional measured factors',y='one replicated raw-input/token entry shared by query and both chains; per-chain bank shared by consumers'),
  limitations='No joint solver/selection/replay yet. Compression factors include actual projection/pool/RMS/RoPE/bank forward+reverse; entry includes reverse. Full-layer totals include redundant replicated attention/MoE, so it is not free, but query-dependent noncompression/bank factor decomposition remains to connect before MILP. Do not sum full-layer totals and compression costs. No speedup claim.')
 if rank==0:(out/'conditional-profile.json').write_text(json.dumps(result,indent=2))
 return result
