"""Bounded BLT row execution overhead diagnostic; no entropy/performance claim."""
import copy,json,os,socket,time,hashlib,subprocess
from pathlib import Path
import torch
import torch.distributed as dist
import cfp.runtime.blt_row as rt
import cfp.runtime.blt as cr
from models.blt_distributed import BLTCross
from models.blt_reference import BLTCore
from workloads.blt.load import load_setting

dist.init_process_group('nccl');torch.cuda.set_device(int(os.environ['LOCAL_RANK']));torch.set_num_threads(1)
rank=dist.get_rank();world=dist.get_world_size();device='cuda'
b=load_setting('workloads/blt/settings.json','calibration_4096');lengths=b['lengths'].tolist();tokens=torch.tensor(b['tokens'].astype('int64'),device=device);ids=rt.row_ids(len(tokens),device)
def fixture(n):return [1]+[32]*(n//32)+([n%32] if n%32 else [])
patches=[fixture(n) for n in lengths]
torch.manual_seed(991);m=BLTCore(encoder_window=2,decoder_window=2).cuda();opt=torch.optim.AdamW(m.parameters(),lr=.001,eps=1e-5,weight_decay=.01)
def step(org='flat'):
 r=rt.train_step(m,opt,tokens[ids],lengths,patches,(org,org));opt.step();return r
for _ in range(2):step()
timings=[]
for repeat in range(3):
 for org in (['flat','grouped'] if repeat%2==0 else ['grouped','flat']):
  dist.barrier();torch.cuda.synchronize();start=time.perf_counter();step(org);torch.cuda.synchronize();ms=(time.perf_counter()-start)*1000
  rows=[None]*world;dist.all_gather_object(rows,ms)
  if rank==0:timings.append(dict(org=org,repeat=repeat,rank_ms=rows,max_rank_ms=max(rows)))
# Instrument exactly one separate steady flat step. Nested timings overlap;
# each wrapper synchronizes, so these are serialized diagnostics, not critical path.
times={};counts={};saved=[]
def wrap(obj,name,label):
 original=getattr(obj,name);saved.append((obj,name,original))
 def measured(*args,**kwargs):
  torch.cuda.synchronize();start=time.perf_counter();out=original(*args,**kwargs);torch.cuda.synchronize()
  times[label]=times.get(label,0)+(time.perf_counter()-start)*1000;counts[label]=counts.get(label,0)+1;return out
 setattr(obj,name,measured)
wrap(rt,'ordinary_forward','ordinary_forward_total')
wrap(rt,'metadata','cross_metadata')
wrap(rt,'fetch','ordinary_or_label_fetch')
wrap(rt,'fetch_backward','ordinary_fetch_reverse')
wrap(rt,'block_queries','ordinary_local_math_forward')
wrap(rt,'reduce_parameter_gradients','all_parameter_sum')
wrap(rt,'gather_output','global_patch_gather')
wrap(rt,'gather_backward','global_patch_gather_reverse')
wrap(rt,'split_apply','global_math_forward')
wrap(cr,'fetch','cross_fetch_or_regroup')
wrap(cr,'fetch_indexed','cross_output_to_row')
wrap(cr,'fetch_backward','cross_fetch_reverse')
wrap(cr,'indexed_backward','cross_output_reverse')
wrap(BLTCross,'local','cross_local_math_forward')
wrap(torch.autograd,'grad','all_local_vjps')
wrap(opt,'step','adamw')
dist.barrier();torch.cuda.synchronize();start=time.perf_counter();r=step();torch.cuda.synchronize();profile_wall=(time.perf_counter()-start)*1000
for obj,name,fn in reversed(saved):setattr(obj,name,fn)
rows=[None]*world;dist.all_gather_object(rows,dict(rank=rank,phase_ms=times,calls=counts,profile_wall_ms=profile_wall))
if rank==0:
 env={k:os.environ.get(k,'<unset>') for k in ['SLURM_CPUS_PER_TASK','OMP_NUM_THREADS','CUDA_LAUNCH_BLOCKING','TORCH_DISTRIBUTED_DEBUG','NCCL_P2P_DISABLE','NCCL_IB_DISABLE','NCCL_DEBUG','NCCL_ALGO','NCCL_PROTO','NCCL_SOCKET_IFNAME']}
 out=Path(f'runs/blt-distributed-overhead-{os.environ["SLURM_JOB_ID"]}');out.mkdir(parents=True,exist_ok=True)
 topology=subprocess.run(['nvidia-smi','topo','-m'],capture_output=True,text=True).stdout
 gpu=subprocess.run(['nvidia-smi','--query-gpu=name,pci.bus_id,memory.total','--format=csv'],capture_output=True,text=True).stdout
 result=dict(scope='FP32 eager row; 16 CPU/4GPU; artificial patches; one serialized profile; no causal CPU comparison',world=world,node=socket.gethostname(),environment=env,topology=topology,gpus=gpu,step_timings=timings,serialized_profile=rows,parameter_tensor_bytes=r['stats']['final_parameter_allreduce_tensor_bytes'],parameter_sum_calls=r['stats']['parameter_sum_calls'],source_hashes={p:hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in ['cfp/runtime/blt_row.py','scripts/profile_blt_overhead.py']})
 (out/'result.json').write_text(json.dumps(result,indent=2)+'\n');print(out,flush=True)
dist.destroy_process_group()
