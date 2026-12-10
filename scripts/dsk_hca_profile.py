import json,time,os,subprocess
import torch
import torch.distributed as dist
from cfp.configuration import identity
from cfp.runtime import dsk_projected_hca as runtime
from cfp.dsk_projected_analysis import feature_legal
from models.dsk_row import reduce_gradients
from workloads.dsk.load import load_setting
def calibrate_hca(model,root,out,snapshot,world,group=None):
 b=load_setting(root/'workloads/dsk/settings.json','calibration_controlled_short8192')
 lengths=[int(b['lengths'][i]) for i in (1,5)];rank=dist.get_rank(group);n=sum(lengths);block=(n+world-1)//world
 torch.manual_seed(117);x=torch.randn(max(0,min(block,n-rank*block)),model.c['width'],device='cuda')*.1;relation=runtime.metadata(lengths,x.device)
 def measure(fn):
  fn();dist.barrier(group=group);torch.cuda.synchronize();t=time.perf_counter()
  for _ in range(2):fn()
  torch.cuda.synchronize();ms=torch.tensor((time.perf_counter()-t)*500,device='cuda');dist.all_reduce(ms,op=dist.ReduceOp.MAX,group=group);return float(ms)
 meta=measure(lambda:runtime.metadata(lengths,x.device));profiles={}
 allowed=['flat','grouped']+(['feature'] if feature_legal(model.c,model.c['head_dim'],world) else [])
 for strategy in allowed:
  def complete():
   model.zero_grad(set_to_none=True);r=runtime.forward(model,x,lengths,strategy,relation=relation,group=group);r.flat.grad=torch.ones_like(r.flat);runtime.backward(r)
  total=measure(complete);r=runtime.forward(model,x,lengths,strategy,relation=relation,group=group)
  def bank():
   v=runtime.bank_forward(r.output.detach(),r.row_ids,len(r.ends),r.dim,strategy,group);runtime.bank_backward(torch.ones_like(v),r.row_ids,strategy,group)
  profiles[strategy]=dict(total_ms=total,bank_ms=measure(bank),communication=r.communication)
 opt=torch.optim.AdamW(model.parameters(),lr=1e-4,eps=1e-8)
 def update():
  for p in model.parameters():p.grad=torch.ones_like(p)
  reduce_gradients(model.parameters(),'bucket',group=group);opt.step()
 common=measure(update);param=sum(p.numel() for p in model.parameters());maxn=4096
 req=dict(stage_group_ranks=dist.get_process_group_ranks(group) if group is not None else list(range(world)),configuration=model.c,world=world,identity=dict(**identity(model.c,world),recipe=runtime.IDENTITY,ratio=128,indexer=False,kernel='FP32 eager full-layer YaRN'),
  profiles=profiles,metadata_ms=meta,parameter_update_ms=common,parameter_elements=param,parameter_shapes={n:list(p.shape) for n,p in model.named_parameters()},
  calibration=dict(lengths=lengths,document_ids=[b['document_ids'][i] for i in (1,5)]),
  memory_bound_bytes=param*32+maxn*model.c['width']*4*128+2*maxn*maxn*4*8+4*1024**3,budget_bytes=16*1024**3)
 if rank==0:
  (out/'hca-request.json').write_text(json.dumps(req,indent=2))
  subprocess.run(['/opt/cfp-workspace/envs/cfp-reference/bin/python','-m','cfp.dsk_hca_planner',str(out/'hca-request.json'),str(out/'hca-plan.json')],check=True,env=dict(os.environ,PYTHONPATH=str(snapshot)+':'+str(root)))
 dist.barrier(group=group);return json.load(open(out/'hca-plan.json'))

