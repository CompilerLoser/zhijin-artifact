import os,json,statistics,subprocess
import torch
import torch.distributed as dist
from scripts.dsk_joint_phases import Phases
from cfp.runtime import dsk_projected_hca as runtime
from cfp.configuration import identity
from cfp.dsk_projected_analysis import feature_legal
from models.dsk_row import reduce_gradients
def calibrate(model,lengths,ids,out,snapshot,root,bound,max_tokens):
 world=dist.get_world_size();rank=dist.get_rank();n=sum(lengths);block=(n+world-1)//world
 torch.manual_seed(117);x=torch.randn(max(0,min(block,n-rank*block)),model.c['width'],device='cuda')*.1
 relation=runtime.metadata(lengths,x.device);raw=[];profiles={}
 def maxima(values):
  v=torch.tensor(values,device='cuda');dist.all_reduce(v,op=dist.ReduceOp.MAX);return v.tolist()
 for strategy in ['flat','grouped']+(['feature'] if feature_legal(model.c,model.c['head_dim'],world) else []):
  def call():
   model.zero_grad(set_to_none=True);r=runtime.forward(model,x,lengths,strategy,relation=relation);r.flat.grad=torch.ones_like(r.flat);runtime.backward(r);return r.communication
  for _ in range(3):call()
  local=[]
  for sample in range(3):
   phases=Phases('row');saved=[]
   for name in ['bank_forward','bank_backward']:
    fn=getattr(runtime,name);saved.append((name,fn))
    def bank(*a,_fn=fn,**kw):
     with phases.phase('bank'):return _fn(*a,**kw)
    setattr(runtime,name,bank)
   try:
    dist.barrier()
    with phases.phase('compression'):communication=call()
   finally:
    for name,fn in saved:setattr(runtime,name,fn)
   ex=phases.exclusive;inc=phases.inclusive;assert abs(sum(ex.values())-inc['compression'])<1e-5
   local.append(dict(sample=sample,rank=rank,strategy=strategy,exclusive_ms=ex,inclusive_ms=inc,communication=communication))
  exclusive=maxima([v['exclusive_ms']['compression'] for v in local]);banks=maxima([v['exclusive_ms']['bank'] for v in local]);totals=maxima([v['inclusive_ms']['compression'] for v in local])
  profiles[strategy]=dict(exclusive_ms=statistics.median(exclusive),bank_ms=statistics.median(banks),total_ms=statistics.median(totals),exclusive_samples_ms=exclusive,bank_samples_ms=banks,total_samples_ms=totals);raw+=local
 def timing(fn):
  for _ in range(3):fn()
  values=[]
  for _ in range(3):
   p=Phases('row');dist.barrier()
   with p.phase('value'):fn()
   values.append(p.inclusive['value'])
  values=maxima(values);return dict(median_ms=statistics.median(values),samples_ms=values)
 meta=timing(lambda:runtime.metadata(lengths,x.device));opt=torch.optim.AdamW(model.parameters(),lr=1e-4,eps=1e-8)
 def update():
  for p in model.parameters():p.grad=torch.ones_like(p)
  reduce_gradients(model.parameters(),'bucket');opt.step()
 common=timing(update);gathered=[None]*world;dist.all_gather_object(gathered,raw)
 req=dict(configuration=model.c,world=world,identity=dict(**identity(model.c,world),recipe=runtime.IDENTITY,ratio=128,indexer=False,kernel='FP32 eager full-layer YaRN',max_tokens=max_tokens),
  profiles=profiles,metadata_ms=meta['median_ms'],parameter_update_ms=common['median_ms'],metadata_samples=meta,update_samples=common,raw_rank_samples=gathered,
  parameter_elements=sum(p.numel() for p in model.parameters()),parameter_shapes={n:list(p.shape) for n,p in model.named_parameters()},
  calibration=dict(lengths=lengths,document_ids=ids,warmup=3,samples=3),memory_bound_bytes=bound,budget_bytes=36*1024**3,domain=dict(max_tokens=max_tokens,query='row'),policy='same-sample exclusive compression/bank; no independent median subtraction')
 if rank==0:
  (out/'hca-request.json').write_text(json.dumps(req,indent=2))
  subprocess.run(['/opt/cfp-workspace/envs/cfp-reference/bin/python','-m','cfp.dsk_hca_planner',str(out/'hca-request.json'),str(out/'hca-plan.json')],check=True,timeout=30,env=dict(os.environ,PYTHONPATH=str(snapshot)+':'+str(root)))
 dist.barrier()
