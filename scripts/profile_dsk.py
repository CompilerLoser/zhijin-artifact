import datetime,json,os
from pathlib import Path
import torch
import torch.distributed as dist
from models.dsk_compress import Compressor
from cfp.runtime.executor import ExecutionPlan,forward,backward
rank=int(os.environ['RANK']);world=int(os.environ['WORLD_SIZE']);local=int(os.environ['LOCAL_RANK'])
torch.cuda.set_device(local)
dist.init_process_group('nccl',timeout=datetime.timedelta(seconds=120),device_id=torch.device('cuda',local))
torch.manual_seed(812)
model=Compressor(256,128); opt=torch.optim.AdamW(model.parameters(),lr=1e-4)
lengths=[582,1824,1402,882];n=sum(lengths);block=(n+world-1)//world
x=torch.randn(min(n,(rank+1)*block)-rank*block,256,device='cuda')
plan=ExecutionPlan('grouped',world)
def step():
    opt.zero_grad(set_to_none=True)
    with torch.profiler.record_function('CFP_forward'):
        r=forward(plan,model,x,lengths,0)
    with torch.profiler.record_function('CFP_local_consumers'):
        loss=.75*r.flat.square().mean()/world
        grad=torch.autograd.grad(loss,r.flat)[0]
    with torch.profiler.record_function('CFP_backward'):
        backward(r,model,grad)
    with torch.profiler.record_function('AdamW'):
        opt.step()
for _ in range(3):step()
dist.barrier();torch.cuda.synchronize()
with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA]) as prof:
    step();torch.cuda.synchronize()
if rank==0:
    out=Path(__file__).resolve().parents[1]/'runs'/('profile-'+os.environ['SLURM_JOB_ID']);out.mkdir(exist_ok=True)
    events=prof.key_averages()
    (out/'operators.txt').write_text('Instrumented one-step aggregates, NOT exclusive critical-path components. Synthetic hidden activations, real-data document lengths.\n'+events.table(sort_by='self_cpu_time_total',row_limit=20)+'\n'+events.table(sort_by='self_device_time_total',row_limit=20))
    print('PROFILE_PASS',flush=True)
dist.destroy_process_group()
