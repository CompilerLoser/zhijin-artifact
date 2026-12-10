"""Independent no-oracle direct DP versus CFP DDD, same math/recipe/packs."""
import os,json,time,datetime,argparse
from pathlib import Path
import torch
import torch.distributed as dist
from torch.nn.attention import sdpa_kernel,SDPBackend
from triton import knobs
from models.hnet_research import ResearchByteHNet
from models.hnet_document_dp import assign_documents,forward,backward
from models.hnet_block import execute_blocks,backward_blocks
from models.hnet_warmup import warm_ema_classes
from workloads.hnet.load import load_setting
rank=int(os.environ['RANK']);world=int(os.environ['WORLD_SIZE']);torch.cuda.set_device(int(os.environ['LOCAL_RANK']));torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False
root=Path(os.environ['CFP_HNET_SNAPSHOT']);out=Path('/opt/cfp-workspace/src/cfp_next/experment/runs')/('hnet-balanced-bench-'+os.environ['SLURM_JOB_ID']);out.mkdir(exist_ok=True)
batches=[]
for name in ['measurement_controlled5_0','measurement_controlled5_1']:
 b=load_setting(root/'workloads/hnet/five_doc_settings.json',name);ls=b['lengths'].tolist();t=torch.tensor(b['tokens'].astype('int64'),device='cuda');offsets=b['offsets'];block=(len(t)+world-1)//world;entry={}
 for mode in ['contiguous','balanced']:
  owners=assign_documents(ls,world,mode,b['document_ids']);own=[i for i,r in enumerate(owners) if r==rank];ids=torch.cat([torch.arange(int(offsets[i]),int(offsets[i+1]),device='cuda') for i in own]) if own else torch.empty(0,dtype=torch.long,device='cuda');entry[mode]=dict(owners=owners,own_docs=own,lengths=[ls[i] for i in own],tokens=t[ids])
 batches.append(dict(name=name,lengths=ls,document_ids=b['document_ids'],entry=entry,row_tokens=t[rank*block:min(len(t),(rank+1)*block)]))
state=dict(mode='prewarm',step=-1);events=[];log=(out/f'events-rank{rank}.jsonl').open('w',buffering=1)
def emit(kind,**kwargs):
 r=dict(kind=kind,rank=rank,**state,**kwargs);events.append(r);log.write(json.dumps(r,default=str)+'\n')
def compiler(**k):
 t=k['times'];emit('compile',kernel=k['src'].name,cache_hit=k['cache_hit'],seconds=(t.ir_initialization+t.store_results+sum(v for _,v in t.lowering_stages))/1e6)
def tuner(**k):emit('autotune',kernel=k['fn'].__name__,cache_hit=k['cache_hit'],seconds=k['duration'])
knobs.compilation.listener=compiler;knobs.autotuning.listener=tuner
parser=argparse.ArgumentParser();parser.add_argument('--modes',nargs='+',choices=['cfp_contiguous','cfp_balanced','direct_balanced'],default=['cfp_contiguous','cfp_balanced','direct_balanced']);modes=parser.parse_args().modes;dedup=all(b['entry']['contiguous']['owners']==b['entry']['balanced']['owners'] for b in batches)
if dedup and 'cfp_contiguous' in modes and 'cfp_balanced' in modes:modes.remove('cfp_balanced')
results=[]
with sdpa_kernel(SDPBackend.MATH):
 warm_ema_classes(emit);dist.init_process_group('nccl',timeout=datetime.timedelta(seconds=420),device_id=torch.device('cuda',torch.cuda.current_device()))
 for mode in modes:
  torch.manual_seed(52);model=ResearchByteHNet().cuda();opt=torch.optim.AdamW(model.parameters(),lr=1e-4)
  for step in range(12):
   b=batches[step%2];mapping='balanced' if mode in ('cfp_balanced','direct_balanced') else 'contiguous';entry=b['entry'][mapping];state.update(mode=mode,step=step);dist.barrier();torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();first=len(events);start=time.perf_counter();opt.zero_grad(set_to_none=True)
   if mode.startswith('cfp_'):
    a=execute_blocks(model,b['row_tokens'],b['lengths'],dict.fromkeys(['encoder','core','decoder'],'document'),step,owner_policy=mapping,document_ids=b['document_ids']);backward_blocks(model);loss=a['loss'];communication=model.communication;counts=communication['selected_counts']
   else:
    a=forward(model,entry['tokens'],entry['lengths'],b['lengths']);backward(model,a);loss=a['global_contribution_loss'];communication=a['dp_communication'];counts=communication['selected_counts']
   opt.step();torch.cuda.synchronize();seconds=time.perf_counter()-start;es=events[first:];tm=torch.tensor(seconds,device='cuda');dist.all_reduce(tm,op=dist.ReduceOp.MAX);global_loss=loss.detach().clone();dist.all_reduce(global_loss)
   results.append(dict(mode=mode,step=step,warm=step<6,window=None if step<6 else (step-6)//2,batch=b['name'],lengths=b['lengths'],owners=entry['owners'],own_docs=entry['own_docs'],local_lengths=entry['lengths'],selected_counts=counts,max_rank_seconds=float(tm),local_seconds=seconds,global_loss=float(global_loss),peak_allocated=torch.cuda.max_memory_allocated(),compile_calls=sum(x['kind']=='compile' for x in es),new_compile=sum(x['kind']=='compile' and not x['cache_hit'] for x in es),autotune_calls=sum(x['kind']=='autotune' for x in es),communication=communication))
   (out/f'rank{rank}.json').write_text(json.dumps(dict(status='RUNNING',steps=results),indent=2));print(rank,mode,step,float(tm)*1000,flush=True);del a,loss
  del model,opt;torch.cuda.empty_cache()
 (out/f'rank{rank}.json').write_text(json.dumps(dict(status='PASS',steps=results,balanced_deduplicated=dedup,recipe=dict(seed=52,lr=1e-4,eps=1e-8,weight_decay=.01,precision='FP32',sdpa='MATH',scan='IEEE'),scope='Pre-read tokens outside timing: direct doc input/doc logits versus CFP row input/row logits. Same contiguous mapping isolates execution+boundary costs,not pure framework overhead. All metadata/FB/requiredstatSUM/paramSUM/Adam timed;diagnostic max/loss reduction and JSON outside. Later modes inherit warm kernel state.'),indent=2));log.close();dist.destroy_process_group()
if rank==0:print('DP_BENCH_PASS',out,flush=True)
