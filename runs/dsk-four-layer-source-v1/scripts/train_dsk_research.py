"""Fixed research DSK LM diagnostic: one complete pack per optimizer step."""
import argparse,os,json,time,gc,hashlib,datetime
from pathlib import Path
import numpy as np
import torch
import torch.distributed as dist
from models.dsk_lm import DSKLM,serial_loss
from models.dsk_row import LayerPlan
from cfp.configuration import research_wide,identity
from cfp.runtime.dsk_lm import forward,backward
from scripts.dsk_pipeline_inputs import load_pair
def run():
 ap=argparse.ArgumentParser();ap.add_argument('--mode',choices=['serial','full','flat_only'],required=True);ap.add_argument('--output',required=True);ap.add_argument('--ratios',nargs='+',type=int,default=[4,128]);ap.add_argument('--max-tokens',type=int,default=4096);ap.add_argument('--settings',nargs='+');ap.add_argument('--csa-plan');ap.add_argument('--hca-plan');ap.add_argument('--warmup',type=int,default=2);ap.add_argument('--window-steps',type=int,default=2);a=ap.parse_args()
 assert a.warmup>=0 and a.window_steps>0
 distributed=a.mode!='serial';world=4 if distributed else 1;rank=int(os.environ.get('RANK',0));local=int(os.environ.get('LOCAL_RANK',0))
 torch.cuda.set_device(local);torch.backends.cuda.matmul.allow_tf32=False
 if distributed:
  dist.init_process_group('nccl',timeout=datetime.timedelta(seconds=45),device_id=torch.device('cuda',local));assert dist.get_world_size()==4
 root=Path('/opt/cfp-workspace/src/cfp_next/experment');snap=Path(os.environ['DSK_SNAPSHOT']);out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
 c=research_wide(json.load(open('/opt/cfp-workspace/qualification/deepseek-port-reference/metadata.json'))['configuration'],'float32')
 from scripts.dsk_pipeline_inputs import load_settings
 packs=load_settings(a.settings,a.max_tokens) if a.settings else load_pair('default4096_pair')
 model=DSKLM(c,packs[0]['lengths'],distributed,ratios=a.ratios,max_tokens=a.max_tokens)
 from scripts.dsk_lm_plans import load_plans
 plans,raw,plan_sources=load_plans(c,4,a.csa_plan or snap/'layer_plans/plan.json',a.hca_plan or snap/'layer_plans/hca-plan.json',a.mode if distributed else 'full',max_tokens=a.max_tokens,ratios=a.ratios)
 equivalent=all(p['full']['selected']==p['flat_only']['selected'] for p in raw)
 if distributed:
  for core in model.layers:core.configure_local(False,'none').configure_compression('projected');core.audit_routes=False
 for b in packs:
  assert len(b['tokens'])==sum(b['lengths'])<=model.max_tokens and all(n>0 for n in b['lengths'])
 bound=model.budget(max(sum(b['lengths']) for b in packs),world,plans if distributed else None,mode='training')
 assert bound['per_rank_bound_bytes']<min(torch.cuda.get_device_properties(local).total_memory,36*1024**3)
 opt=torch.optim.AdamW(model.parameters(),lr=1e-4,eps=1e-8);index=0;losses=[];lastcomm=None
 inputs=[]
 for b in packs:
  n=sum(b['lengths']);block=(n+world-1)//world;lo=rank*block;hi=min(n,lo+block)
  inputs.append(torch.tensor(b['tokens'][lo:hi].astype(np.int64),device='cuda'))
 def step():
  nonlocal index,lastcomm
  i=index%len(packs);b=packs[i];tokens=inputs[i];opt.zero_grad(set_to_none=True)
  if distributed:
   record=forward(model,tokens,b['lengths'],plans);lastcomm=backward(model,record);loss=record['loss'].detach()
  else:
   logits,kl=model(tokens,b['lengths']);objective,_=serial_loss(logits,kl,tokens,b['lengths']);objective.backward();loss=objective.detach()
  if index==0:assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
  opt.step();index+=1
  # Release record/graph and retain only scalar losses outside timed windows.
  return loss
 start=time.perf_counter()
 for _ in range(a.warmup):last=step()
 torch.cuda.synchronize();warm_seconds=time.perf_counter()-start
 gc.collect();torch.cuda.empty_cache();baseline=torch.cuda.memory_allocated();windows=[]
 for w in range(3):
  if distributed:dist.barrier()
  torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();start=time.perf_counter();first=index
  for _ in range(a.window_steps):last=step()
  torch.cuda.synchronize();seconds=time.perf_counter()-start
  elapsed=torch.tensor(seconds,device='cuda')
  if distributed:dist.all_reduce(elapsed,op=dist.ReduceOp.MAX)
  global_loss=last.clone()
  if distributed:dist.all_reduce(global_loss)
  windows.append(dict(step_indices=list(range(first,index)),pack_indices=[j%len(packs) for j in range(first,index)],window_seconds=float(elapsed),ms_per_optimizer_step=float(elapsed)*1000/a.window_steps,last_global_loss=float(global_loss),peak_allocated=torch.cuda.max_memory_allocated(),peak_reserved=torch.cuda.max_memory_reserved(),end_allocated=torch.cuda.memory_allocated()))
 result=dict(ratios=model.ratios,layer_seeds=model.layer_seeds,template_policy='same-type layer Plan reuse; no depth-specific activation recalibration or cross-layer planning',plan_sources=plan_sources,planning_scope='CSA query/compression joint; per-layer Plans, HCA fixed row; no cross-layer search',mode=a.mode,labels=['full','flat_only'] if distributed and equivalent else [a.mode],equivalent_plans=equivalent,world=world,rank=rank,configuration=c,kernel_policy='FP32/eager/dropout0; same mathematical model; serial direct reference kernels, SPMD projected recipe',seed=314,optimizer=dict(name='AdamW',lr=1e-4,eps=1e-8),step_definition='one complete pack, CE/pack valid targets + CSA KL/pack tokens; one AdamW; cycling explicit whole-pack order; HCA no KL',inputs=[dict(lengths=b['lengths'],tokens=sum(b['lengths']),targets=sum(b['lengths'])-len(b['lengths']),ids=b['document_ids'],sha256=b['sha256']) for b in packs],plans=raw if distributed else None,source_manifest_sha256=hashlib.sha256((snap/'manifest.json').read_bytes()).hexdigest(),warmup_steps=a.warmup,warmup_seconds=warm_seconds,baseline_allocated=baseline,windows=windows,parameter_bucket=lastcomm,memory_bound=bound,oracle_present=False,scope='prototype diagnostic, no formal evaluation or scaling claim')
 (out/f'rank{rank}.json').write_text(json.dumps(result,indent=2))
 if distributed:dist.destroy_process_group()
if __name__=='__main__':run()
