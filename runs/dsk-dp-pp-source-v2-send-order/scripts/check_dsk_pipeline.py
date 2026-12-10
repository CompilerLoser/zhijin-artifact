"""One PP2 x SPMD2 correctness instance: two variable microbatches, two AdamW steps."""
import os,json,time,socket,gc,types
from pathlib import Path
import numpy as np
import torch
import torch.distributed as dist
from torch.nn import functional as F
from scripts.bench_dsk_local import setup,compare,counters
from scripts.check_dsk_lm import batches
from models.dsk_lm import DSKLM
from scripts.dsk_pipeline_inputs import load_pair,stage_bound
from cfp.configuration import identity as config_identity
from models.dsk_row import LayerPlan,RowLayer
from cfp.runtime.dsk_pipeline import stage_forward,stage_backward,finish_stage,send_forward,receive_forward,send_backward,receive_backward,complete

def run():
 preparation_start=time.perf_counter()
 rank,world,c,out=setup('dsk-pipeline');assert world in (4,8,16)
 same_state=os.environ.get('DSK_SAME_STATE_DIAGNOSTIC','0')=='1'
 bench_only=os.environ.get('DSK_BENCH_ONLY','0')=='1';compiled=os.environ.get('DSK_COMPILE','0')=='1'
 setting=os.environ.get('DSK_SETTING','complete_640_1082');assert bench_only or setting=='complete_640_1082'
 ratios=[int(v) for v in os.environ.get('DSK_RATIOS','4,4').split(',')];assert ratios in ([4,4],[4,128])
 backend=os.environ.get('DSK_BACKEND','source');assert backend in ('source','projected')
 if ratios==[4,128]:assert backend=='projected' and not compiled and not same_state
 organization=os.environ.get('DSK_PLAN','flat');assert organization in ('flat','grouped')
 if os.environ.get('DSK_OUTPUT'):
  out=Path(os.environ['DSK_OUTPUT']).resolve();assert out.is_relative_to(Path('/opt/cfp-workspace'));out.mkdir(parents=True,exist_ok=True)
 width=world//2
 stage=rank//width;spmd=rank%width
 groups=[dist.new_group(list(range(i*width,(i+1)*width))) for i in range(2)]
 pairs=[dist.new_group([i,i+width]) for i in range(width)]
 group=groups[stage];pair=pairs[spmd];peer=rank+width if stage==0 else rank-width
 mapping=[None]*world
 dist.all_gather_object(mapping,dict(rank=rank,stage=stage,spmd_rank=spmd,peer=peer,host=socket.gethostname()))
 if world in (8,16):
  hosts=[{r["host"] for r in mapping if r["stage"]==i} for i in range(2)]
  assert len(hosts[0])==len(hosts[1])==world//8 and not hosts[0].intersection(hosts[1]),mapping
 packs=load_pair(setting);total_tokens=sum(sum(b['lengths']) for b in packs);total_targets=sum(sum(b['lengths'])-len(b['lengths']) for b in packs)
 model=DSKLM(c,packs[0]['lengths'],True,ratios=ratios)
 model.layers=torch.nn.ModuleList([model.layers[stage]])
 if stage==0:
  for name in ['head','hc_head_fn','hc_head_scale','hc_head_base','norm']:delattr(model,name)
 else:del model.embedding
 core=model.layers[0];core.configure_local(compiled,'none').configure_compression(backend);core.audit_routes=not bench_only
 if not bench_only:
  ref=DSKLM(c,packs[0]['lengths'],ratios=ratios);ref.audit_activations=True
  for layer in ref.layers:
   layer.audit_routes=True
   if compiled:
    # Same pure-local numerical policy in the serial oracle. ReferenceLayer
    # still performs the full serial decoder; no distributed execute is used.
    RowLayer.configure_local(layer,True,'none')
    layer.hc_pre=types.MethodType(RowLayer.hc_pre,layer)
    layer.hc_post=types.MethodType(RowLayer.hc_post,layer)
  del layer
  ropt=torch.optim.AdamW(ref.parameters(),lr=1e-4,eps=1e-8)
 opt=torch.optim.AdamW(model.parameters(),lr=1e-4,eps=1e-8)
 plan=LayerPlan('row',organization,organization,width);plan_provenance=None
 if ratios==[4,128]:
  directory=Path(os.environ.get('DSK_LAYER_PLAN_DIR',str(Path(os.environ['DSK_SNAPSHOT'])/'layer_plans')))
  if os.environ.get('DSK_CALIBRATE_STAGE','0')=='1':
   import copy
   from scripts.dsk_projected_profile import calibrate
   from scripts.dsk_hca_profile import calibrate_hca
   directory.mkdir(parents=True,exist_ok=True)
   probe=copy.deepcopy(core)
   fn=calibrate if stage==0 else calibrate_hca
   fn(probe,Path('/opt/cfp-workspace/src/cfp_next/experment'),directory,Path(os.environ['DSK_SNAPSHOT']),width,group=group)
   del probe;gc.collect();torch.cuda.empty_cache()
   dist.barrier()
  filename='plan.json' if stage==0 else 'hca-plan.json'
  selected=json.load(open(directory/filename))['full'];plan=LayerPlan(**selected['selected'])
  assert plan.world==width and selected['ratio']==ratios[stage]
  actual=config_identity(core.c,width)
  assert all(selected['identity'][k]==v for k,v in actual.items())
  plan_provenance=dict(source_directory=str(directory),stage_group_ranks=dist.get_process_group_ranks(group),topology=[m for m in mapping if m['stage']==stage],profile_identity=selected['identity'],ratio=selected['ratio'],scope='per-layer calibration selection + fixed PP, no cross-layer/PP search')
 preparation_seconds=time.perf_counter()-preparation_start
 parameter_bytes=sum(p.numel()*4 for p in model.parameters())
 local_rows=sum(max(0,min(sum(b['lengths'])-spmd*((sum(b['lengths'])+width-1)//width),(sum(b['lengths'])+width-1)//width)) for b in packs)
 boundary_bytes=local_rows*c['hc_mult']*c['width']*4*2
 bound=parameter_bytes*8+(2 if stage==0 else 1)*4*1024**3+boundary_bytes*64+(32*total_tokens*c['vocab_size'] if stage==1 else 0)
 def validate():
  checks=[];steps=[]
  for step in range(2):
   if same_state and step==1:
    from scripts.dsk_pipeline_diagnostic import align_reference
    align_reference(model,opt,ref,ropt,width)
   opt.zero_grad(set_to_none=True);ropt.zero_grad(set_to_none=True);records={};trace=[];live=set();peak_live=0;packets={}
   torch.cuda.reset_peak_memory_stats();dist.barrier();torch.cuda.synchronize();first_start=time.perf_counter()
   def event(kind,micro):
    trace.append(dict(kind=kind,micro=micro,live=sorted(live),host_seconds=time.monotonic()))
   if stage==0:
    # Fixed 1F1B for PP2, two microbatches: warm F0, steady F1/B0,
    # cooldown B1. Stage1 independently performs F0/B0 then F1/B1.
    for micro,b in enumerate(packs):
     n=sum(b['lengths']);block=(n+width-1)//width;lo=spmd*block;hi=min(n,lo+block)
     tokens=torch.tensor(b['tokens'][lo:hi].astype(np.int64),device='cuda')
     event('F-start',micro)
     rec=stage_forward(model,stage,tokens,b['lengths'],plan,group,(step,micro),total_tokens,total_targets)
     records[micro]=rec;live.add(micro);peak_live=max(peak_live,len(live));event('F-complete',micro)
     packets[micro]=send_forward(rec,tokens,peer,pair,total_tokens,total_targets);event('send-F-posted',micro)
    assert records[0].core_record is not records[1].core_record
    assert records[0].x.shape!=records[1].x.shape and peak_live==2
    for micro in range(2):
     rec=records[micro];dy=receive_backward(rec,peer,pair);event('B-start',micro)
     stage_backward(model,rec,dy);live.remove(micro);event('B-complete',micro);complete(packets.pop(micro))
   else:
    for micro in range(2):
     event('recv-F-start',micro)
     tokens,lengths,activation,nt,nv=receive_forward((step,micro),peer,pair)
     assert (nt,nv)==(total_tokens,total_targets)
     event('F-start',micro)
     rec=stage_forward(model,stage,tokens,lengths,plan,group,(step,micro),nt,nv,activation)
     records[micro]=rec;live.add(micro);peak_live=max(peak_live,len(live));event('F-complete',micro)
     event('B-start',micro);dx=stage_backward(model,rec);live.remove(micro);event('B-complete',micro)
     complete(send_backward(rec.identity,dx,peer,pair));event('send-B-complete',micro)
   assert not live and core.row_record is None
   sync=finish_stage(model,group)
   local_loss=sum(r.objective.detach() for r in records.values());dist.all_reduce(local_loss)
   torch.cuda.synchronize();pipeline_seconds=time.perf_counter()-first_start
   pipeline_peak=torch.cuda.max_memory_allocated();serial_total=0.;routes=[]
   # Serial oracle evaluated only after real PP execution; it is not the source
   # of stage1 tokens/activations or any payload in the pipeline.
   for micro,b in enumerate(packs):
    lengths=b['lengths'];n=sum(lengths);block=(n+width-1)//width;lo=spmd*block;hi=min(n,lo+block)
    tokens=torch.tensor(b['tokens'].astype(np.int64),device='cuda');logits,kl=ref(tokens,lengths)
    valid=torch.ones(n,device='cuda',dtype=torch.bool);valid[torch.tensor(lengths,device='cuda').cumsum(0)-1]=False
    rows=torch.where(valid)[0]
    loss=F.cross_entropy(logits[valid],tokens[rows+1],reduction='sum')/total_targets+kl.sum()/total_tokens
    loss.backward();serial_total+=float(loss.detach())
    rec=records[micro]
    compare(rec.x.grad,ref.activation_inputs[stage].grad[lo:hi],f's{step}-m{micro}-stage-input-grad',checks)
    if stage==1:compare(rec.logits,logits[lo:hi],f's{step}-m{micro}-logits',checks)
    else:compare(rec.y,ref.activation_inputs[1][lo:hi],f's{step}-m{micro}-boundary-output',checks)
    rc=ref.layers[stage]
    reference_ids=rc.audit_compressed_ids if ratios[stage]==128 else rc.topk_ids
    routes.append(dict(ratio=ratios[stage],micro=micro,topk_mismatch=int((rec.routes[0].sort(1).values!=reference_ids[lo:hi].sort(1).values).any(1).sum()),moe_mismatch=int((rec.routes[1]!=rc.route_ids[lo:hi]).any(1).sum())))
    del logits,kl,loss;ref.activation_inputs=[]
   compare(local_loss,local_loss.new_tensor(serial_total),f's{step}-global-loss',checks)
   rp=dict(ref.named_parameters());nearzero=[]
   for name,p in model.named_parameters():
    reference_name=name.replace('layers.0.',f'layers.{stage}.');q=rp[reference_name]
    compare(p.grad,q.grad,f's{step}-{reference_name}-grad',checks)
    mask=(p.grad.abs()<1e-7)&(q.grad.abs()<1e-7)
    if mask.any():
     a=p.grad[mask];b=q.grad[mask]
     nearzero.append(dict(parameter=reference_name,elements=int(mask.sum()),max_grad_difference=float((a-b).abs().max()),
      hypothetical_fresh_adam_update_difference=float((a/(a.abs()+1e-8)-b/(b.abs()+1e-8)).abs().max()*1e-4)))
   opt.step();ropt.step()
   for name,p in model.named_parameters():compare(p,rp[name.replace('layers.0.',f'layers.{stage}.')],f's{step}-{name}-update',checks)
   param_bytes=sum(p.numel()*4 for p in model.parameters());inflight=2 if stage==0 else 1
   activation_bytes=sum(r.x.numel()*4+r.y.numel()*4 for r in records.values())
   bound=param_bytes*8+inflight*4*1024**3+activation_bytes*64+(32*total_tokens*c['vocab_size'] if stage==1 else 0)
   steps.append(dict(step=step,same_state_aligned=bool(same_state and step==1),pipeline_seconds=pipeline_seconds,compile_counters=counters(),loss=float(local_loss),serial_loss=serial_total,peak_live_records=peak_live,trace=trace,routes=routes,synchronization=sync,
    invocations=[dict(identity=r.identity,lengths=r.lengths,activation_shape=list(r.x.shape),communication=r.communication,input_grad_norm=float(r.x.grad.norm())) for r in records.values()],
    memory=dict(stage_training_bound_bytes=bound,inflight_slots=inflight,stage_parameter_optimizer_bucket_bytes=param_bytes*8,
     boundary_activation_and_p2p_copies_bytes=activation_bytes*4,measured_pipeline_peak_bytes=pipeline_peak,
     measured_validation_peak_bytes=torch.cuda.max_memory_allocated(),peak_scope='pipeline peak includes resident serial reference state; validation peak includes serial forward/backward'),
    nearzero=sorted(nearzero,key=lambda x:x['hypothetical_fresh_adam_update_difference'],reverse=True)[:12]))
   del records,rec,rp;dist.barrier()
  passed=all(x['passed'] for x in checks) and all(not(r['topk_mismatch'] or r['moe_mismatch']) for s in steps for r in s['routes'])
  return checks,steps,passed
 checks,steps,passed=([],[],True) if bench_only else validate()
 data=dict(status=('BENCH_ONLY' if bench_only else ('DIAGNOSTIC_PASS' if same_state else 'PASS')) if passed else 'FAIL',same_state_diagnostic=same_state,independent_trajectory_claim=not same_state and not bench_only,ratios=ratios,backend=backend,plan_provenance=plan_provenance,bench_only=bench_only,configuration=c,setting=setting,compiled=compiled,kernel_policy='local mHC pre/post compile, donated_buffer=False' if compiled else 'eager',preparation_seconds=preparation_seconds,reference_policy="same compiled local mHC, full serial decoder" if compiled else "eager serial",rank=rank,stage=stage,spmd_rank=spmd,mapping=mapping,plan=plan.__dict__,checks=checks,steps=steps,
  normalization=dict(total_tokens=total_tokens,total_valid_targets=total_targets,KL='sum of CSA-only per-token KL / total_tokens; HCA contributes zero',CE='sum / total_valid_targets',optimizer='AdamW lr1e-4 eps1e-8 FP32'),
  inputs=[dict(lengths=b['lengths'],document_ids=b['document_ids'],sha256=b['sha256']) for b in packs],
  snapshot=os.environ['DSK_SNAPSHOT'],scope='fixed PP2 x stage-SPMD, configurable local math, two real variable microbatches and two steps; reused legal row/flat core Plan, no pipeline-global planning or mesh search')
 # Write validation before timing so a diagnostic failure never loses evidence.
 (out/f'rank{rank}.json').write_text(json.dumps(data,indent=2))
 statuses=[None]*world;dist.all_gather_object(statuses,data['status'])
 if not all(s in ('PASS','BENCH_ONLY','DIAGNOSTIC_PASS') for s in statuses):
  dist.destroy_process_group();raise AssertionError('Raw validation errors retained')
 if os.environ.get('DSK_VALIDATE_ONLY','0')=='1':
  if rank==0:print(out,statuses,'validation complete',flush=True)
  dist.destroy_process_group();return
 if not bench_only:del ref,ropt
 gc.collect();torch.cuda.synchronize();torch.cuda.empty_cache()
 core.audit_routes=False
 for name in ('topk_ids','route_ids','audit_query_ids','audit_compressed_ids'):
  if hasattr(core,name):delattr(core,name)
 opt.zero_grad(set_to_none=True)
 from scripts.dsk_pipeline_training import measure_training
 data['training_pairs']=[]
 for pair_name in os.environ.get('DSK_TRAIN_SETTINGS',setting).split(','):
  train_packs=load_pair(pair_name);nt=sum(sum(b['lengths']) for b in train_packs);nv=sum(sum(b['lengths'])-len(b['lengths']) for b in train_packs)
  memory_bound=stage_bound(model,train_packs,stage,spmd,width)
  fits=all(sum(b['lengths'])<=model.max_tokens for b in train_packs) and memory_bound<=torch.cuda.get_device_properties(torch.cuda.current_device()).total_memory
  ok=torch.tensor(int(fits),device='cuda');dist.all_reduce(ok,op=dist.ReduceOp.MIN)
  if not int(ok):
   data['training_pairs'].append(dict(setting=pair_name,status='SKIPPED_DOMAIN_OR_BUDGET',stage_bound=memory_bound));continue
  result=measure_training(model,opt,stage,spmd,width,group,pair,peer,plan,train_packs,nt,nv,memory_bound,warmup=int(os.environ.get('DSK_WARMUP','2')),measurement_steps=int(os.environ.get('DSK_MEASURE_STEPS','12')),window_steps=int(os.environ.get('DSK_WINDOW_STEPS','4')))
  result.update(setting=pair_name,status='MEASURED',total_tokens=nt,total_valid_targets=nv,inputs=[dict(lengths=b['lengths'],document_ids=b['document_ids'],sha256=b['sha256']) for b in train_packs])
  data['training_pairs'].append(result)
 if len(data['training_pairs'])==1:data['training_only']=data['training_pairs'][0]
 data['final_compile_counters']=counters()
 from torch._dynamo.utils import compilation_time_metrics
 data['compile_runtime_seconds']={k:sum(v) for k,v in compilation_time_metrics.items()}
 (out/f'rank{rank}.json').write_text(json.dumps(data,indent=2))
 if rank==0:print(out,statuses,'training-only measurements complete',flush=True)
 dist.destroy_process_group()
if __name__=='__main__':run()

