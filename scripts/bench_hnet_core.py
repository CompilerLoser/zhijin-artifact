import os,json,time,datetime,hashlib
from pathlib import Path
import torch
import torch.distributed as dist
from models.hnet_distributed import DistributedHNet,HNetPlan
from models.hnet_reference import HNetCore,ema_scan
from workloads.hnet.load import load_setting
rank=int(os.environ['RANK']);world=int(os.environ['WORLD_SIZE']);torch.cuda.set_device(int(os.environ['LOCAL_RANK']))
dist.init_process_group('nccl',timeout=datetime.timedelta(seconds=300),device_id=torch.device('cuda',int(os.environ['LOCAL_RANK'])))
torch.backends.cuda.matmul.allow_tf32=False;torch.set_num_threads(1)
root=Path(__file__).resolve().parents[1];out=root/'runs'/('hnet-bench-'+os.environ['SLURM_JOB_ID']);out.mkdir(exist_ok=True)
batch=load_setting(root/'workloads/hnet/settings.json','measurement_4096');lengths=batch['lengths'].tolist();n=sum(lengths)
ids=torch.tensor(batch['tokens'].astype('int64'),device='cuda').float();freq=torch.arange(1,17,device='cuda').float()
full=[torch.sin((ids[:,None]+1)*freq[None,:]*(.13+i*.017))+.2*torch.cos((ids[:,None]+1)*freq[None,:]*.071) for i in range(2)]
block=(n+world-1)//world;lo=rank*block;hi=min(n,lo+block);cot=torch.cos(torch.arange(lo*16,hi*16,device='cuda').reshape(hi-lo,16)*.037)
planning=json.load(open(root/'runs'/os.environ.get('CFP_HNET_PLAN_DIR','hnet-core-1784840')/'plan.json'))
if os.environ.get('CFP_RECALIBRATE')=='1':
 from scripts.hnet_profile import select_plan
 torch.cuda.synchronize();start=time.perf_counter();planning=select_plan(root,out,world);torch.cuda.synchronize();calibration_seconds=time.perf_counter()-start
else:calibration_seconds=planning.get('calibration_seconds')
assert planning['selected'].get('kernel_identity', 'python-loop-v1')==HNetCore().ema_kernel_identity
plans=[('auto',HNetPlan(**planning['selected'])),('manual_grouped',HNetPlan('grouped',world)),('manual_replicated',HNetPlan('replicated',world))]
results=[]
for label,plan in plans:
 torch.manual_seed(710);model=DistributedHNet().cuda();opt=torch.optim.AdamW(model.parameters(),lr=1e-4)
 def step(j):
  x=full[j%2][lo:hi].detach().requires_grad_(True);opt.zero_grad(set_to_none=True)
  a=model.execute(x,lengths,plan,j);loss=(a['output']*cot).sum()/(n*16)+.01*a['aux_loss']
  model.execute_backward(loss);opt.step()
 step(0);windows=[]
 for window in range(3):
  dist.barrier();torch.cuda.synchronize();start=time.perf_counter()
  for j in range(2):step(window*2+j+1)
  torch.cuda.synchronize();ms=torch.tensor((time.perf_counter()-start)*500,device='cuda');dist.all_reduce(ms,op=dist.ReduceOp.MAX);windows.append(float(ms))
 results.append(dict(label=label,plan=plan.__dict__,windows_ms=windows,last_counts=model.communication['counts']))
# One direct EMA fwd+bwd measurement on the real initial selection; bounded diagnosis.
torch.manual_seed(710);ref=HNetCore().cuda()
with torch.no_grad():probs,mask,_=ref.route(full[0],lengths)
counts=[int(x.sum()) for x in mask.split(lengths)];v=torch.randn(sum(counts),16,device='cuda',requires_grad=True);p=probs[mask,1].detach().requires_grad_(True)
def ema_step():
 y=ref.scan(v,p,counts);torch.autograd.grad(y,(v,p),torch.ones_like(y))
ema_step();torch.cuda.synchronize();start=time.perf_counter();ema_step();torch.cuda.synchronize();ema_ms=(time.perf_counter()-start)*1000
if rank==0:
 record=dict(status='PASS',job=os.environ['SLURM_JOB_ID'],results=results,ema_forward_backward_ms=ema_ms,initial_selected_counts=counts,
  input=dict(setting='measurement_4096',lengths=lengths,document_ids=batch['document_ids']),calibration_seconds=calibration_seconds,
  policy='FP32 same initialization/input sequence/AdamW and numerical kernel for every layout. Auto Plan selected once; manual constants use identical static lowered driver. Full step includes Router, metadata, communication, local VJPs, parameter allreduce and AdamW; no oracle in timing.',
  kernel=getattr(ref,'ema_kernel_identity','python-loop-v1'))
 (out/'result.json').write_text(json.dumps(record,indent=2));print(json.dumps(record),flush=True)
dist.destroy_process_group()
