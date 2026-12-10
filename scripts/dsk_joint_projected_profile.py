"""Six calibration contexts (q x same chain strategy), not18-plan GPU search."""
import os,json,time,statistics,subprocess,hashlib
from pathlib import Path
import numpy as np
import torch
import torch.distributed as dist
from scripts.dsk_joint_phases import Phases
from models.dsk_row import RowLayer,LayerPlan
from cfp.configuration import identity
from workloads.dsk.load import load_setting
RECIPE='dsk-csa4-joint-exclusive-phases-v1'
def calibrate(c,root,out,snapshot,setting=None,max_tokens=4096,memory_bounds=None):
 rank=dist.get_rank();world=dist.get_world_size()
 b=load_setting(root/'workloads/dsk/settings.json',setting or 'calibration_controlled_short8192')
 selected=list(range(len(b['lengths']))) if setting else [1,5]
 lengths=[int(b['lengths'][i]) for i in selected]
 ts=np.concatenate([b['tokens'][b['offsets'][i]:b['offsets'][i+1]] for i in selected]);assert sum(lengths)<=max_tokens
 n=sum(lengths);block=(n+world-1)//world;lo=rank*block;hi=min(n,lo+block)
 tokens=torch.tensor(ts[lo:hi].astype(np.int64),device='cuda')
 torch.manual_seed(117);full=torch.randn(n,c['hc_mult'],c['width'],device='cuda')*.1;cot=torch.cos(torch.arange(full.numel(),device='cuda').reshape_as(full)*.037)
 raw=[]
 for query in ['row','replicated']:
  for strategy in ['flat','grouped','feature']:
   model=RowLayer(c,lengths,'O',device='cuda').initialize(314).configure_local(False,'bucket').configure_compression('projected')
   opt=torch.optim.AdamW(model.parameters(),lr=1e-4,eps=1e-8);plan=LayerPlan(query,strategy,strategy,world)
   def step(phases=None):
    opt.zero_grad(set_to_none=True);x=full[lo:hi].clone().requires_grad_(True)
    y,kl=model.execute(x,tokens,lengths,plan);model.execute_backward((y*cot[lo:hi]).sum()/full.numel()+kl.sum()/n)
    if phases:
     with phases.phase('update'):opt.step()
    else:opt.step()
   for _ in range(3):step()
   for sample in range(3):
    dist.barrier()
    with Phases(query) as phases:
     with phases.phase('total'):step(phases)
    ex=phases.exclusive;inc=phases.inclusive
    error=sum(ex.values())-inc['total'];assert abs(error)<1e-5,(ex,inc,error)
    raw.append(dict(rank=rank,query=query,strategy=strategy,sample=sample,exclusive_ms=ex,inclusive_ms=inc,partition_error_ms=error,source_loads=phases.loads))
   del model,opt
 gathered=[None]*world;dist.all_gather_object(gathered,raw)
 if rank==0:
  allraw=[x for rr in gathered for x in rr]
  def samples(q,s,key):return [max(next(x for x in rr if x['query']==q and x['strategy']==s and x['sample']==i)['exclusive_ms'].get(key,0.) for rr in gathered) for i in range(3)]
  factors={};queries={}
  for q in ['row','replicated']:
   factors[q]={c:{} for c in ['attention','indexer']}
   for chain in factors[q]:
    for s in ['flat','grouped','feature']:
     factors[q][chain][s]={}
     for field,key in [('compression','compression:'+chain),('bank','bank:'+chain)]:
      values=samples(q,s,key);factors[q][chain][s][field]=statistics.median(values);factors[q][chain][s][field+'_samples_ms']=values
   queries[q]={}
   for field,key in [('noncompression','total'),('entry','entry'),('bucket','bucket'),('update','update')]:
    values=[v for s in ['flat','grouped','feature'] for v in samples(q,s,key)]
    queries[q][field]=statistics.median(values);queries[q][field+'_samples_ms']=values
  param=sum(p.numel() for p in RowLayer(c,lengths,'O',device='cpu').initialize(314).parameters())
  maxn=max_tokens
  bounds={q:param*32+maxn*c['hc_mult']*c['width']*4*64+((maxn if q=='replicated' else (maxn+world-1)//world)*maxn*c['heads']*4*8)+4*1024**3 for q in ['row','replicated']}
  req=dict(identity=dict(**identity(c,world),recipe=RECIPE,kernel='FP32 eager full-layer YaRN',**({'max_tokens':max_tokens} if setting else {})),configuration=c,world=world,source=str(snapshot/'models/dsk_compress.py'),query=queries,factors=factors,
   memory_bound_bytes=memory_bounds or bounds,budget_bytes=(36 if memory_bounds else 16)*1024**3,domain=dict(max_tokens=maxn,ratio=4,external='row->row',precision='float32'),
   calibration=dict(lengths=lengths,ids=[b['document_ids'][i] for i in selected],setting=setting,warmup_per_context=3,samples_per_context=3),
   raw_rank_samples=allraw,aggregation='same-rank nested exclusive intervals first; per-phase max-rank then median3, query unary median9 across3contexts. Componentwise max/median additive approximation may exceed actual critical path; no subtraction of independent medians, no clamps.',
   parameter_shapes={k:list(p.shape) for k,p in model_parameters(c,lengths).items()},
   source_manifest_hash=hashlib.sha256((snapshot/'manifest.json').read_bytes()).hexdigest())
  (out/'joint-request.json').write_text(json.dumps(req,indent=2))
  subprocess.run(['/opt/cfp-workspace/envs/cfp-reference/bin/python','-m','cfp.dsk_joint_projected_planner',str(out/'joint-request.json'),str(out/'joint-plan.json')],check=True,timeout=30,env=dict(os.environ,PYTHONPATH=str(snapshot)+':'+str(root)))
 dist.barrier();return json.load(open(out/'joint-plan.json'))
def model_parameters(c,lengths):
 return dict(RowLayer(c,lengths,'O',device='cpu').initialize(314).named_parameters())
