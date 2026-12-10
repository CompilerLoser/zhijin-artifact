"""No-oracle fixed research LM training, existing Plan/profile + complete packs."""
import argparse,json,os,time,datetime
from pathlib import Path
import torch
import torch.distributed as dist
from torch.nn.attention import sdpa_kernel,SDPBackend
from triton import knobs
from models.hnet_research import ResearchByteHNet,CONFIG
from models.hnet_block import execute_blocks,backward_blocks
from models.hnet_warmup import warm_ema_classes
from workloads.hnet.load import load_setting

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--plan',type=Path,required=True);ap.add_argument('--settings',type=Path,required=True)
 ap.add_argument('--batches',nargs='+',default=['measurement_fourdoc_0','measurement_fourdoc_1']);ap.add_argument('--modes',nargs='+',choices=['reuse_off','reuse_on'],default=['reuse_off','reuse_on'])
 ap.add_argument('--warm-steps',type=int,default=6);ap.add_argument('--windows',type=int,default=3);ap.add_argument('--steps-per-window',type=int,default=2);ap.add_argument('--output',type=Path,required=True);args=ap.parse_args()
 rank=int(os.environ['RANK']);world=int(os.environ['WORLD_SIZE']);local=int(os.environ['LOCAL_RANK']);torch.cuda.set_device(local);torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False
 config=dict(CONFIG,name=CONFIG['name']+'-multidoc',max_tokens=16384,max_doc_bytes=4096,selected_row_core=True,sdpa='MATH');recipe=dict(seed=52,optimizer='AdamW',lr=1e-4,eps=1e-8,weight_decay=.01,betas=[.9,.999],aux_weight=.01,dropout=0,precision='FP32',sdpa='MATH',official_scan='IEEE')
 planning=json.loads(args.plan.read_text());assert planning['identity']['world']==world
 assert planning['identity']['configuration']==config,'Plan numerical configuration/domain mismatch'
 assert planning['identity']['policy']=='eager-local/SDPA-MATH/official-ieee'
 assert planning['memory']['estimated_bytes']<=planning['domain']['budget_bytes']
 candidates=planning['analysis']['block_candidates'];assert 'selected_row' in candidates['core']
 # Input hashes are source integrity metadata, NOT a calibration whitelist.
 batches=[]
 for name in args.batches:
  b=load_setting(args.settings,name);ls=b['lengths'].tolist();assert sum(ls)<=planning['domain']['max_tokens'] and max(ls)<=planning['domain']['max_doc_bytes'] and len(ls)<=planning['domain']['max_documents']
  t=torch.tensor(b['tokens'].astype('int64'),device='cuda');block=(len(t)+world-1)//world;batches.append(dict(name=name,lengths=ls,document_ids=b['document_ids'],local=t[rank*block:min(len(t),(rank+1)*block)]))
 modes=[dict(label=label,aliases=[label],plan=dict(encoder='document',core='selected_row',decoder='document'),reuse=label=='reuse_on') for label in args.modes]
 args.output.mkdir(parents=True,exist_ok=True);events=[];state=dict(mode='prewarm',step=-1)
 log=(args.output/f'events-rank{rank}.jsonl').open('w',buffering=1)
 def emit(kind,**data):
  row=dict(kind=kind,rank=rank,**state,**data);events.append(row);log.write(json.dumps(row,default=str)+'\n')
 oldc=knobs.compilation.listener;oldt=knobs.autotuning.listener
 def compiler(**kw):
  t=kw['times'];src=kw['src'];emit('compile',kernel=src.name,cache_hit=kw['cache_hit'],seconds=(t.ir_initialization+t.store_results+sum(v for _,v in t.lowering_stages))/1e6,attrs={src.fn.arg_names[k[0]]:v for k,v in src.attrs.items()})
  if oldc is not None:oldc(**kw)
 def tuner(**kw):
  emit('autotune',kernel=kw['fn'].__name__,cache_hit=kw['cache_hit'],seconds=kw['duration'])
  if oldt is not None:oldt(**kw)
 knobs.compilation.listener=compiler;knobs.autotuning.listener=tuner
 results=[];collective_calls=[0];original_a2a=dist.all_to_all_single
 def counted_a2a(*a,**k):
  collective_calls[0]+=1;return original_a2a(*a,**k)
 dist.all_to_all_single=counted_a2a
 with sdpa_kernel(SDPBackend.MATH):
  warm=warm_ema_classes(emit);print(f'rank={rank} class_warm_complete',flush=True)
  dist.init_process_group('nccl',timeout=datetime.timedelta(seconds=420),device_id=torch.device('cuda',local))
  for mode in modes:
   torch.manual_seed(recipe['seed']);model=ResearchByteHNet().cuda();model.research_configuration=config;assert sum(p.numel() for p in model.parameters())==planning['identity']['parameter_elements']
   model.core.latent_mapping_reuse=mode['reuse'];model.research_configuration=dict(config,latent_mapping_reuse=mode['reuse'])
   opt=torch.optim.AdamW(model.parameters(),lr=recipe['lr'],eps=recipe['eps'],weight_decay=recipe['weight_decay'],betas=tuple(recipe['betas']))
   for step in range(args.warm_steps+args.windows*args.steps_per_window):
    batch=batches[step%len(batches)];state.update(mode=mode['label'],step=step);dist.barrier();torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();first=len(events);calls_before=collective_calls[0];start=time.perf_counter()
    opt.zero_grad(set_to_none=True);a=execute_blocks(model,batch['local'],batch['lengths'],mode['plan'],step);backward_blocks(model);opt.step();torch.cuda.synchronize();seconds=time.perf_counter()-start
    measured=events[first:];value=torch.tensor(seconds,device='cuda');dist.all_reduce(value,op=dist.ReduceOp.MAX);loss=a['loss'].detach().clone();dist.all_reduce(loss)
    protocol=model.communication['core_internal']['latent_protocol_counts'];expected=1 if mode['reuse'] else 6
    assert protocol['counts_calls']==protocol['ids_calls']==protocol['distinct_mapping_objects']==expected and protocol['value_calls']==protocol['adjoint_calls']==6
    actual_calls=collective_calls[0]-calls_before
    assert actual_calls==(32 if mode['reuse'] else 42),actual_calls
    results.append(dict(mapping_recipe='invocation-map-v1' if mode['reuse'] else 'per-layer-map-v1',actual_all_to_all_calls=actual_calls,mode=mode['label'],aliases=mode['aliases'],plan=mode['plan'],step=step,warm=step<args.warm_steps,window=None if step<args.warm_steps else (step-args.warm_steps)//args.steps_per_window,batch=batch['name'],lengths=batch['lengths'],document_ids=batch['document_ids'],local_seconds=seconds,max_rank_seconds=float(value),global_loss=float(loss),peak_allocated=torch.cuda.max_memory_allocated(),communication=model.communication,compile_calls=sum(e['kind']=='compile' for e in measured),new_compile=sum(e['kind']=='compile' and not e['cache_hit'] for e in measured),autotune_calls=sum(e['kind']=='autotune' for e in measured)))
    (args.output/f'rank{rank}.json').write_text(json.dumps(dict(status='RUNNING',configuration=config,recipe=recipe,steps=results),indent=2));print(json.dumps(dict(rank=rank,mode=mode['label'],step=step,ms=float(value)*1000)),flush=True);del a
   del model,opt;torch.cuda.empty_cache()
  result=dict(status='PASS',configuration=config,recipe=recipe,planning_source_only_not_reprofiled=planning,modes=modes,warmup=warm,steps=results,scope='Independent no-oracle process. Same seed/new Adam each mode;same alternating complete-pack sequence. Later strategies reuse warmed kernel state. Timed full FB/metadata/communication/oneparameterSUM/Adam;diagnostic max/loss reductions and result writes outside timing. Listener observation overhead included. No input whitelist or source-hash-triggered reprofiling.')
  (args.output/f'rank{rank}.json').write_text(json.dumps(result,indent=2));dist.destroy_process_group()
 dist.all_to_all_single=original_a2a
 log.close()
 if rank==0:print('TRAIN_PASS',args.output,flush=True)
if __name__=='__main__':main()
