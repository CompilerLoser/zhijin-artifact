"""One bucket correctness case, bounded pure-math compile diagnostic, no matrix."""
import copy,json,os,socket,time,hashlib,traceback
from pathlib import Path
import torch
import torch.distributed as dist
import cfp.runtime.blt_row as rt
from models.blt_reference import BLTCore,next_byte_loss
from workloads.blt.load import load_setting

dist.init_process_group('nccl');torch.cuda.set_device(int(os.environ['LOCAL_RANK']));torch.set_num_threads(1)
rank=dist.get_rank();world=dist.get_world_size();device='cuda'
# Caches are per-own-job/rank, within the permitted prefix; no environment install.
cache=Path('/opt/cfp-workspace/cache/cfp-next-inputs-20261210')/f'compile-{os.environ["SLURM_JOB_ID"]}'/str(rank)
cache.mkdir(parents=True,exist_ok=True)
os.environ['TORCHINDUCTOR_CACHE_DIR']=str(cache);os.environ['TRITON_CACHE_DIR']=str(cache/'triton');os.environ['TORCHINDUCTOR_COMPILE_THREADS']='1'

def fixture(n,size):return [1]+[size]*(n//size)+([n%size] if n%size else [])
data=[]
for name,size in [('calibration_4096',32),('measurement_2048',23)]:
 b=load_setting('workloads/blt/settings.json',name);lengths=b['lengths'].tolist();tokens=torch.tensor(b['tokens'].astype('int64'),device=device);ids=rt.row_ids(len(tokens),device)
 data.append((tokens[ids],lengths,[fixture(n,size) for n in lengths],tokens,ids))

def make():
 torch.manual_seed(991);m=BLTCore(encoder_window=2,decoder_window=2).cuda();o=torch.optim.AdamW(m.parameters(),lr=.001,eps=1e-5,weight_decay=.01);return m,o

def step(m,o,org='flat',mode='bucket',batch=0):
 local,lengths,patches,_,_=data[batch]
 r=rt.train_step(m,o,local,lengths,patches,(org,org),gradient_mode=mode)
 return r

def errors(m,r,serial,full,loss,ids):
 a=torch.cat([p.grad.flatten() for p in m.parameters()]);b=torch.cat([p.grad.flatten() for p in serial.parameters()])
 return dict(logits_abs=float((r['logits']-full.detach()[ids]).abs().max()),loss_abs=abs(float(r['loss'])-float(loss.detach())),gradient_abs=float((a-b).abs().max()),gradient_rel=float((a-b).norm()/b.norm()))
# Exactly one new bucket-mode correctness case vs complete serial.
m,opt=make();serial=copy.deepcopy(m);ropt=torch.optim.AdamW(serial.parameters(),lr=.001,eps=1e-5,weight_decay=.01)
local,lengths,patches,tokens,ids=data[0];full=serial(tokens,lengths,patches)['logits'];loss=next_byte_loss(full,tokens,lengths);loss.backward()
r=step(m,opt);err=errors(m,r,serial,full,loss,ids);opt.step();ropt.step();err['adamw_abs']=max(float((p.detach()-q.detach()).abs().max()) for p,q in zip(m.parameters(),serial.parameters()))
assert err['gradient_rel']<3e-4 and err['logits_abs']<3e-5 and err['loss_abs']<3e-6 and err['adamw_abs']<3e-5,err
errorrows=[None]*world;dist.all_gather_object(errorrows,err)
# Direct same-job reduction diagnostic, plus whole step times under BOTH modes.
reduction=[];walls=[]
for mode in ['individual','bucket']:
 m,o=make();step(m,o,mode=mode);o.step()
 for org in ['flat','grouped']:
  step(m,o,org,mode);o.step()
  for rep in range(3):
   dist.barrier();torch.cuda.synchronize();t=time.perf_counter();r=step(m,o,org,mode);o.step();torch.cuda.synchronize();elapsed=(time.perf_counter()-t)*1000
   rows=[None]*world;dist.all_gather_object(rows,elapsed)
   if rank==0:walls.append(dict(mode=mode,org=org,repeat=rep,rank_ms=rows,max_rank_ms=max(rows)))
 # Independent gradients for latency microdiagnostic, NOT applied to optimizer.
 for p in m.parameters():p.grad=torch.ones_like(p)
 dist.barrier();torch.cuda.synchronize();t=time.perf_counter();rt.reduce_parameter_gradients(m,mode);torch.cuda.synchronize();elapsed=(time.perf_counter()-t)*1000
 rows=[None]*world;dist.all_gather_object(rows,elapsed)
 if rank==0:reduction.append(dict(mode=mode,rank_ms=rows,max_rank_ms=max(rows)))
# One shared numerical implementation for flat/grouped. Compile ONLY local
# block_queries, never counts/metadata/fetch/collectives or whole train_step.
eager_math=rt.block_queries;compile_result={};compile_walls=[]
try:
 torch._dynamo.reset();torch._dynamo.utils.counters.clear()
 rt.block_queries=torch.compile(eager_math,fullgraph=True,dynamic=True)
 m,o=make();reference=copy.deepcopy(m)
 # Capture first compilation and shape change, counters are cumulative per rank.
 observations=[]
 for batch in [0,1,0]:
  local,lengths,patches,tokens,ids=data[batch]
  reference.zero_grad(set_to_none=True);full=reference(tokens,lengths,patches)['logits'];loss=next_byte_loss(full,tokens,lengths);loss.backward()
  dist.barrier();torch.cuda.synchronize();t=time.perf_counter();r=step(m,o,batch=batch);torch.cuda.synchronize();elapsed=(time.perf_counter()-t)*1000
  e=errors(m,r,reference,full,loss,ids)
  assert e['gradient_rel']<3e-4 and e['logits_abs']<3e-5 and e['loss_abs']<3e-6,e
  observations.append(dict(batch=batch,ms=elapsed,errors=e,counters={k:dict(v) for k,v in torch._dynamo.utils.counters.items() if k in ['stats','frames','aot_autograd','graph_break']}))
 # Model/reference remain same state above (no optimizer update) for gradient comparison.
 for org in ['flat','grouped']:
  step(m,o,org);o.step()
  for rep in range(3):
   dist.barrier();torch.cuda.synchronize();t=time.perf_counter();step(m,o,org);o.step();torch.cuda.synchronize();elapsed=(time.perf_counter()-t)*1000
   rows=[None]*world;dist.all_gather_object(rows,elapsed)
   if rank==0:compile_walls.append(dict(org=org,repeat=rep,rank_ms=rows,max_rank_ms=max(rows)))
 compile_result=dict(status='passed',observations=observations)
except Exception as exc:
 compile_result=dict(status='blocked',error=repr(exc),traceback=traceback.format_exc()[-6000:])
finally:rt.block_queries=eager_math
rows=[None]*world;dist.all_gather_object(rows,compile_result)
if rank==0:
 out=Path(f'runs/blt-distributed-bucket-compile-{os.environ["SLURM_JOB_ID"]}');out.mkdir(parents=True,exist_ok=True)
 result=dict(node=socket.gethostname(),cpus=os.environ.get('SLURM_CPUS_PER_TASK'),bucket_correctness=errorrows,reduction_diagnostic=reduction,eager_step_timings=walls,compile_rank_results=rows,compiled_step_timings=compile_walls,scope='artificial patches; one FP32 bucket; only block_queries compiled; no representative performance claim',source_hashes={p:hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in ['cfp/runtime/blt_row.py','models/blt_row.py','scripts/check_blt_bucket_compile.py']})
 (out/'result.json').write_text(json.dumps(result,indent=2)+'\n');print(out,flush=True)
dist.destroy_process_group()
