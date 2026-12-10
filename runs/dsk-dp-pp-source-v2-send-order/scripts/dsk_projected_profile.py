import time,json,subprocess,os
import torch
import torch.distributed as dist
from cfp.configuration import identity
from cfp.dsk_projected_analysis import analyze
from cfp.runtime import dsk_projected as runtime
from models.dsk_layer import LayerCompressor
from models.dsk_compress import metadata
from models.dsk_row import reduce_gradients
from workloads.dsk.load import load_setting
def calibrate(model,root,out,snapshot,world,group=None):
 rank=dist.get_rank(group)
 b=load_setting(root/'workloads/dsk/settings.json','calibration_controlled_short8192')
 lengths=[int(b['lengths'][i]) for i in (1,5)];ids=[b['document_ids'][i] for i in (1,5)]
 n=sum(lengths);block=(n+world-1)//world;local=max(0,min(block,n-rank*block))
 torch.manual_seed(117);source=torch.randn(local,model.c['width'],device='cuda')*.1
 relation=metadata(lengths,source.device)
 def measure(fn):
  fn();dist.barrier(group=group);torch.cuda.synchronize();start=time.perf_counter()
  for _ in range(2):fn()
  torch.cuda.synchronize();ms=torch.tensor((time.perf_counter()-start)*500,device='cuda');dist.all_reduce(ms,op=dist.ReduceOp.MAX,group=group);return float(ms)
 proof=analyze(snapshot/'models/dsk_compress.py',model.c,world);profiles={}
 metadata_ms=measure(lambda:metadata(lengths,source.device))
 for chain,prefix,dim in [('attention','attention__compress__',model.c['head_dim']),('indexer','attention__indexer__compress__',model.c['index_dim'])]:
  adapter=LayerCompressor(model,prefix,dim);profiles[chain]={}
  for s in proof['candidates'][chain]:
   def complete():
    model.zero_grad(set_to_none=True);r=runtime.forward(adapter,source,lengths,s,relation=relation,group=group)
    r.flat.grad=torch.ones_like(r.flat);runtime.backward(r)
   total=measure(complete)
   record=runtime.forward(adapter,source,lengths,s,relation=relation,group=group)
   def bank():
    value=runtime.bank_forward(record.output.detach(),record.row_ids,len(record.ends),dim,s,group)
    runtime.bank_backward(torch.ones_like(value),record.row_ids,s,group)
   bank_ms=measure(bank)
   profiles[chain][s]=dict(total_ms=total,bank_ms=bank_ms,communication=record.communication)
 opt=torch.optim.AdamW(model.parameters(),lr=1e-4,eps=1e-8)
 def update():
  for p in model.parameters():p.grad=torch.ones_like(p)
  reduce_gradients(model.parameters(),'bucket',group=group);opt.step()
 common=measure(update)
 maxn=4096;param=sum(p.numel() for p in model.parameters())
 bound=param*32+maxn*model.c['width']*4*128+2*maxn*maxn*4*8+4*1024**3
 req=dict(stage_group_ranks=dist.get_process_group_ranks(group) if group is not None else list(range(world)),ratio=4,parameter_elements=param,parameter_shapes={n:list(p.shape) for n,p in model.named_parameters()},configuration=model.c,world=world,identity=dict(**identity(model.c,world),recipe=runtime.IDENTITY,kernel='FP32 eager full-layer YaRN'),
  source=str(snapshot/'models/dsk_compress.py'),profiles=profiles,metadata_ms=metadata_ms,parameter_update_ms=common,
  calibration=dict(lengths=lengths,document_ids=ids,source_activation='seed117 random normalized-width fixture; real document index distribution'),
  memory_bound_bytes=bound,budget_bytes=16*1024**3,domain=dict(max_tokens=maxn,query='row',precision='float32'))
 if rank==0:
  (out/'request.json').write_text(json.dumps(req,indent=2))
  subprocess.run(['/opt/cfp-workspace/envs/cfp-reference/bin/python','-m','cfp.dsk_projected_planner',str(out/'request.json'),str(out/'plan.json')],check=True,env=dict(os.environ,PYTHONPATH=str(snapshot)+':'+str(root)))
 dist.barrier(group=group);return json.load(open(out/'plan.json'))

