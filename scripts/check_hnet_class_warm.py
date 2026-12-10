"""One fixed-pack diagnostic; native Triton listeners, unchanged training math."""
import os,time,json,datetime
from pathlib import Path
import torch
import torch.distributed as dist
from triton import knobs
rank=int(os.environ['RANK']);torch.cuda.set_device(int(os.environ['LOCAL_RANK']));torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False
root=Path(os.environ['CFP_HNET_SNAPSHOT']);out=Path('/opt/cfp-workspace/src/cfp_next/experment/runs')/('hnet-class-warm-'+os.environ['SLURM_JOB_ID']);out.mkdir(exist_ok=True)
log=(out/f'events-rank{rank}.jsonl').open('w',buffering=1);state=dict(plan='initialization',step=-1,phase='init');events=[]
def emit(kind,**data):
 row=dict(kind=kind,rank=rank,**state,**data);events.append(row);log.write(json.dumps(row,default=str)+'\n')
old_compile=knobs.compilation.listener;old_tune=knobs.autotuning.listener
def compilation(**kw):
 t=kw['times'];stages=list(t.lowering_stages);us=t.ir_initialization+t.store_results+sum(v for _,v in stages)
 src=kw['src'];names=src.fn.arg_names
 fields=dict(source_hash=src.hash(),signature=src.signature,constants={names[k[0]]:v for k,v in src.constants.items()},attrs={names[k[0]]:v for k,v in src.attrs.items()})
 emit('compile',**fields,kernel=getattr(kw['src'],'name',str(kw['src'])),cache_hit=kw['cache_hit'],seconds=us/1e6,stages_us=stages,ir_initialization_us=t.ir_initialization,store_results_us=t.store_results)
 if old_compile is not None:old_compile(**kw)
def tuning(**kw):
 emit('autotune',kernel=kw['fn'].__name__,key=str(kw['key']),cache_hit=kw['cache_hit'],seconds=kw['duration'],configs=len(kw['configs_timings']))
 if old_tune is not None:old_tune(**kw)
knobs.compilation.listener=compilation;knobs.autotuning.listener=tuning
from models.hnet_research import ResearchByteHNet,CONFIG
from models.hnet_block import execute_blocks,backward_blocks
from workloads.hnet.load import load_setting
b=load_setting(root/'workloads/hnet/multidoc_settings.json','measurement_fourdoc_0');ls=b['lengths'].tolist();assert ls==[3669,2987,3897,3871]
t=torch.tensor(b['tokens'].astype('int64'),device='cuda');world=int(os.environ['WORLD_SIZE']);block=(len(t)+world-1)//world;local=t[rank*block:min(len(t),(rank+1)*block)]
from models.hnet_warmup import warm_ema_classes
state.update(plan='EMA-class-warm',step=-1,phase='EMA-VJP')
warmup=warm_ema_classes(emit)
(out/f'warm-rank{rank}.json').write_text(json.dumps(warmup,indent=2))
print(f'rank={rank} finite_class_warm_complete_before_collectives',flush=True)
dist.init_process_group('nccl',timeout=datetime.timedelta(seconds=420),device_id=torch.device('cuda',torch.cuda.current_device()))
results=[]
for label,layout in [('DDD','document'),('RRR','replicated')]:
 state.update(plan=label,step=-1,phase='initialize');torch.manual_seed(52);model=ResearchByteHNet().cuda();opt=torch.optim.AdamW(model.parameters(),lr=1e-4);plan=dict.fromkeys(('encoder','core','decoder'),layout)
 for step in range(15):
  state.update(step=step,phase='start');dist.barrier();torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();first=len(events);start=time.perf_counter();phases={}
  opt.zero_grad(set_to_none=True)
  for phase,fn in [('forward',lambda:execute_blocks(model,local,ls,plan,step)),('backward',lambda:backward_blocks(model)),('optimizer',lambda:opt.step())]:
   state['phase']=phase;emit('phase_begin');ts=time.perf_counter()
   if phase=='forward':a=fn()
   else:fn()
   torch.cuda.synchronize();phases[phase]=time.perf_counter()-ts;emit('phase_end',seconds=phases[phase])
  torch.cuda.synchronize();seconds=time.perf_counter()-start;state['phase']='step_end'
  v=torch.tensor(seconds,device='cuda');dist.all_reduce(v,op=dist.ReduceOp.MAX)
  observed=events[first:];comp=[x for x in observed if x['kind']=='compile'];tunes=[x for x in observed if x['kind']=='autotune']
  row=dict(plan=label,step=step,warm=step<6,window=None if step<6 else (step-6)//3,local_seconds=seconds,max_rank_seconds=float(v),phases=phases,selected_counts=model.communication['selected_counts'],own_docs=model.communication['own_docs'],peak_allocated=torch.cuda.max_memory_allocated(),compile_calls=len(comp),new_compile_count=sum(not x['cache_hit'] for x in comp),compile_seconds=sum(x['seconds'] for x in comp),autotune_calls=len(tunes),autotune_seconds=sum(x['seconds'] or 0 for x in tunes),communication=model.communication)
  results.append(row);(out/f'rank{rank}.json').write_text(json.dumps(dict(status='RUNNING',configuration=CONFIG,lengths=ls,document_ids=b['document_ids'],steps=results),indent=2));print(json.dumps(dict(rank=rank,plan=label,step=step,max_rank_seconds=float(v),selected_counts=row['selected_counts'],new_compile=row['new_compile_count'],autotune=row['autotune_calls'])),flush=True);del a
 del model,opt
 torch.cuda.empty_cache()
(out/f'rank{rank}.json').write_text(json.dumps(dict(status='PASS',configuration=CONFIG,lengths=ls,document_ids=b['document_ids'],steps=results,warmup=warmup,snapshot=str(root),scope='No oracle;6warm+3x3steps per strategy, identical seed/new AdamW per strategy. Native compile/autotune listeners and phase synchronizations/logging add observation overhead. Nested compile/autotune durations are not additive.'),indent=2));log.close();dist.destroy_process_group()
if rank==0:print('PASS',out,flush=True)
