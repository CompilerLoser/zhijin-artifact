"""Real calibration samples; independent node/edge measurements, never full-plan profiling."""
import json,time,subprocess,hashlib
import torch
import torch.distributed as dist
from torch.nn import functional as F
from models.hnet_block import BlockContext,core_block,LAYOUTS
from models.hnet_training import lm_budget,sum_gradient_bucket
from cfp.runtime.transport import fetch
from workloads.hnet.load import load_setting

def calibrate(model,root,out,policy,settings_path=None,settings=None):
 rank=dist.get_rank();world=dist.get_world_size();profiles=[]
 expanded=getattr(model,'research_configuration',{}).get('selected_row_core',False)
 choices=[LAYOUTS,(*LAYOUTS,'selected_row') if expanded else LAYOUTS,LAYOUTS]
 external=lambda layout:'document' if layout=='selected_row' else layout
 def measure(fn):
  fn();dist.barrier();torch.cuda.synchronize();start=time.perf_counter()
  for _ in range(2):fn()
  torch.cuda.synchronize();v=torch.tensor((time.perf_counter()-start)*500,device='cuda');dist.all_reduce(v,op=dist.ReduceOp.MAX)
  return float(v)
 for setting in (settings or ('calibration_4096','calibration_2048')):
  batch=load_setting(settings_path or root/'workloads/hnet/settings.json',setting)
  lengths=batch['lengths'].tolist();tokens=torch.tensor(batch['tokens'].astype('int64'),device='cuda')
  ctx=BlockContext(lengths,tokens.device);local=tokens[ctx.rows];cost={}
  encoded=model.encoder(model.embedding(tokens),lengths).detach().requires_grad_(True)
  full=model.core(encoded,lengths);counts=full['selected_counts'];core_output=full['output'].detach()
  del full
  cost['y_shared_identity']=measure(lambda:BlockContext(lengths,tokens.device))
  for layout in LAYOUTS:
   ids=ctx.ids_for(layout);lens=ctx.lengths_for(layout)
   def encoder():
    model.zero_grad(set_to_none=True)
    if lens:model.encoder(model.embedding(tokens[ids]),lens).sum().backward()
   cost['x_encoder_'+layout]=measure(encoder)
   def core():
    model.zero_grad(set_to_none=True);x=encoded[ids].detach().requires_grad_(True)
    y,aux,_=core_block(model.core,x,ctx,layout);(y.sum()+.01*aux).backward()
   cost['x_core_'+layout]=measure(core)
   def decoder():
    model.zero_grad(set_to_none=True);x=core_output[ids].detach().requires_grad_(True)
    y=model.decoder(x,lens) if lens else x*1;y.sum().backward()
   cost['x_decoder_'+layout]=measure(decoder)
   def entry():
    raw,_=fetch(local[:,None].float(),ids,ctx.n)
    nxt=(ctx.rows+1).clamp(max=ctx.n-1)
    if layout=='replicated':target=raw[nxt]
    else:target,_=fetch(local[:,None].float(),nxt,ctx.n)
   cost['y_entry_'+layout]=measure(entry)
   source=core_output[ids]
   def exit():
    v,r,_=ctx.convert(source,layout,'row');ctx.reverse(torch.ones_like(v),r)
   cost['y_exit_'+layout]=measure(exit)
  if expanded:
   from models.hnet_core_row import forward as selected_forward,paired_backward as selected_backward
   def selected_core():
    model.zero_grad(set_to_none=True);x=encoded[ctx.doc_ids].detach().requires_grad_(True)
    y,aux,_,record,_=selected_forward(model.core,x,ctx)
    selected_backward(record,torch.ones_like(y),aux.new_tensor(.01))
   cost['x_core_selected_row']=measure(selected_core)
  for i in range(2):
   for src in choices[i]:
    for dst in choices[i+1]:
     source=encoded[ctx.ids_for(external(src))].detach()
     def edge():
      v,r,_=ctx.convert(source,external(src),external(dst));ctx.reverse(torch.ones_like(v),r)
     cost[f'z_{i}_{src}_{dst}']=measure(edge)
  # Actual local row head/CE + backward; parameter synchronization/AdamW
  # measured once below and added once, independent of layout.
  ends=torch.tensor(lengths,device='cuda').cumsum(0)-1;valid=~(ctx.rows[:,None]==ends[None]).any(1)
  def head():
   model.zero_grad(set_to_none=True);x=core_output[ctx.rows].detach().requires_grad_(True)
   F.cross_entropy(model.head(x)[valid],tokens[(ctx.rows[valid]+1)],reduction='sum').div(ctx.n-len(lengths)).backward()
  cost['y_common_training']=measure(head)
  profiles.append(dict(sample=dict(setting=setting,lengths=lengths,document_ids=batch['document_ids'],counts=counts),cost=cost))
 opt=torch.optim.AdamW(model.parameters(),lr=1e-4)
 def sync_update():
  for p in model.parameters():p.grad=torch.ones_like(p)
  sum_gradient_bucket(model.parameters());opt.step()
 common=measure(sync_update)
 for p in profiles:p['cost']['y_common_training']+=common
 config=getattr(model,'research_configuration',None)
 params=sum(p.numel() for p in model.parameters())
 if config:
  from models.hnet_research import budget
  memory=budget(config['max_tokens'],params,config.get('max_doc_bytes'));memory['configuration']=dict(config)
  if expanded:
   extra=config['max_tokens']*(config['latent_layers']*config['latent']*4*4+config['outer']*4*4+8*8)
   memory['parts']['selected_row_fetch_and_adjoint_buffers']=extra;memory['estimated_bytes']+=extra
  identity=dict(world=world,configuration=config,configuration_sha256=hashlib.sha256(json.dumps(config,sort_keys=True).encode()).hexdigest(),parameter_elements=params,policy=policy,kernel=model.core.ema_kernel_identity)
  domain=dict(max_tokens=config['max_tokens'],max_documents=config['max_documents'],max_doc_bytes=config.get('max_doc_bytes',config['max_tokens']),budget_bytes=36*1024**3)
 else:
  memory=lm_budget(4096,params);identity=dict(world=world,width=16,state=16,precision='float32',policy=policy,kernel=model.core.ema_kernel_identity)
  domain=dict(max_tokens=4096,max_documents=16,budget_bytes=4*1024**3)
 req=dict(profiles=profiles,identity=identity,domain=domain,memory=memory,
  bucket_optimizer_ms=common,recipe='forward+local VJP per node; counts/IDs/values and paired reverse per edge; shared entry+targets; exit+reverse; row head/CE, one true SUM bucket and AdamW')
 if rank==0:
  (out/'request.json').write_text(json.dumps(req,indent=2))
  subprocess.run(['/opt/cfp-workspace/envs/cfp-reference/bin/python','-m','cfp.hnet_block_planner',str(out/'request.json'),str(out/'plan.json')],check=True,cwd=root)
 dist.barrier();return json.load(open(out/'plan.json'))

