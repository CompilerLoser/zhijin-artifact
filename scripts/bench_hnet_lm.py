import os,json,time,datetime
from pathlib import Path
import torch
import torch.distributed as dist
from models.hnet_lm import ByteHNet
from models.hnet_distributed import HNetPlan
from models.hnet_document import execute_document,document_backward
from models.hnet_training import compile_latent,compilation_counts,lm_budget
from scripts.hnet_lm_calibrate import select_plan_lm
from workloads.hnet.load import load_setting
rank=int(os.environ['RANK']);world=int(os.environ['WORLD_SIZE']);local=int(os.environ['LOCAL_RANK']);torch.cuda.set_device(local)
dist.init_process_group('nccl',timeout=datetime.timedelta(seconds=600),device_id=torch.device('cuda',local));torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False
root=Path(__file__).resolve().parents[1];out=root/'runs'/('hnet-lm-bench-'+os.environ['SLURM_JOB_ID']);out.mkdir(exist_ok=True)
compiled=os.environ.get('CFP_HNET_COMPILE')=='1'
def initialize(document=False):
 torch.manual_seed(52);model=ByteHNet(distributed=not document).cuda();policy=compile_latent(model.core) if compiled else 'eager';return model,policy
probe,policy=initialize();torch.cuda.synchronize();start=time.perf_counter();planning=select_plan_lm(root,out,world,probe,policy);torch.cuda.synchronize();calibration_seconds=time.perf_counter()-start
del probe
assert planning['local_compute_policy']==policy
batch=load_setting(root/'workloads/hnet/settings.json','measurement_4096');lengths=batch['lengths'].tolist();tokens=torch.tensor(batch['tokens'].astype('int64'),device='cuda');n=len(tokens);block=(n+world-1)//world;lo=rank*block;hi=min(n,lo+block)
labels=['auto_core','manual_core_grouped','manual_core_replicated','manual_document'];results=[]
for label in labels:
 model,current_policy=initialize(label=='manual_document');assert current_policy==policy
 opt=torch.optim.AdamW(model.parameters(),lr=1e-4)
 plan=HNetPlan(**planning['selected']) if label=='auto_core' else HNetPlan('replicated' if label=='manual_core_replicated' else 'grouped',world)
 budget=lm_budget(4096,sum(p.numel() for p in model.parameters()));assert n<=budget['max_tokens']
 def step(j):
  opt.zero_grad(set_to_none=True)
  if label=='manual_document':
   a=execute_document(model,tokens[lo:hi],lengths,j);document_backward(model)
  else:
   a=model.execute(tokens[lo:hi],lengths,plan,j);model.execute_backward()
  opt.step();return a
 step(0);windows=[];torch.cuda.reset_peak_memory_stats()
 for window in range(3):
  dist.barrier();torch.cuda.synchronize();start=time.perf_counter()
  for j in range(2):a=step(1+window*2+j)
  torch.cuda.synchronize();ms=torch.tensor((time.perf_counter()-start)*500,device='cuda');dist.all_reduce(ms,op=dist.ReduceOp.MAX);windows.append(float(ms))
 final_loss=a['loss'].detach().clone();dist.all_reduce(final_loss)
 results.append(dict(label=label,windows_ms=windows,final_global_loss=float(final_loss),plan=plan.__dict__ if label!='manual_document' else 'manual whole-document oracle',
  peak_allocated=torch.cuda.max_memory_allocated(),peak_reserved=torch.cuda.max_memory_reserved(),peak_scope='training model only, no serial oracle',
  communication=model.communication,compilation=compilation_counts(),budget=budget))
 del a,model,opt
(out/f'rank{rank}.json').write_text(json.dumps(results,indent=2))
if rank==0:
 r=dict(status='PASS',job=os.environ['SLURM_JOB_ID'],world=world,policy=policy,planning=planning,calibration_seconds=calibration_seconds,
  input=dict(setting='measurement_4096',lengths=lengths,document_ids=batch['document_ids']),results=results,snapshot=os.environ['CFP_HNET_SNAPSHOT'],
  scope='same initialized true byte LM, real measurement docs, optimizer/whole-step timing; manual document oracle is outside core-only planner')
 (out/'result.json').write_text(json.dumps(r,indent=2));print(json.dumps(dict(status='PASS',job=os.environ['SLURM_JOB_ID'])),flush=True)
dist.destroy_process_group()
