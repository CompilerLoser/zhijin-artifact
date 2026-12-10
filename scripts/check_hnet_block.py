import os,json,time,datetime
from pathlib import Path
import torch
import torch.distributed as dist
from models.hnet_lm import ByteHNet
from models.hnet_block import execute_blocks,backward_blocks
from models.hnet_document import execute_document,document_backward
from models.hnet_distributed import HNetPlan
from models.hnet_training import compile_latent,compilation_counts,lm_budget
from scripts.hnet_block_calibrate import calibrate
from workloads.hnet.load import load_setting
rank=int(os.environ['RANK']);world=int(os.environ['WORLD_SIZE']);local=int(os.environ['LOCAL_RANK']);torch.cuda.set_device(local)
dist.init_process_group('nccl',timeout=datetime.timedelta(seconds=420),device_id=torch.device('cuda',local));torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False
root=Path(__file__).resolve().parents[1];out=root/'runs'/('hnet-block-'+os.environ['SLURM_JOB_ID']);out.mkdir(exist_ok=True)
def initialize(distributed=False,compiled=True):
 torch.manual_seed(52);m=ByteHNet(distributed=distributed).cuda()
 policy=compile_latent(m.core) if compiled else 'eager'
 return m,policy
probe,policy=initialize();torch.cuda.synchronize();start=time.perf_counter();planning=calibrate(probe,root,out,policy);torch.cuda.synchronize();calibration_seconds=time.perf_counter()-start
del probe
assert planning['identity']['policy']==policy
def batch(setting):
 b=load_setting(root/'workloads/hnet/settings.json',setting);ls=b['lengths'].tolist();t=torch.tensor(b['tokens'].astype('int64'),device='cuda')
 assert len(t)<=planning['domain']['max_tokens'] and len(ls)<=planning['domain']['max_documents']
 block=(len(t)+world-1)//world;lo=rank*block;hi=min(len(t),lo+block)
 return b,ls,t,lo,hi
checks=[]
# Each mixed assignment exercises both directions of the two distinct edges.
cases=[('mixed_D_R_D',dict(encoder='document',core='replicated',decoder='document'),['calibration_2048']),
 ('mixed_R_D_R',dict(encoder='replicated',core='document',decoder='replicated'),['calibration_2048']),
 ('auto',planning['selected'],['measurement_2048','measurement_4096'])]
for label,plan,settings in cases:
 model,_=initialize();reference,_=initialize(compiled=False);reference.load_state_dict(model.state_dict())
 opt=torch.optim.AdamW(model.parameters(),lr=1e-4);ropt=torch.optim.AdamW(reference.parameters(),lr=1e-4)
 for invocation,setting in enumerate(settings):
  b,ls,t,lo,hi=batch(setting);opt.zero_grad(set_to_none=True);ropt.zero_grad(set_to_none=True)
  a=execute_blocks(model,t[lo:hi],ls,plan,invocation);r=reference(t,ls);errors=[]
  def check(x,y,name):
   assert x is not None and y is not None,name
   x=x.detach();y=y.detach()
   errors.append(dict(name=name,max_abs=float((x-y).abs().max()),relative_l2=float((x-y).norm()/y.norm().clamp(min=1e-12))))
   torch.testing.assert_close(x,y,rtol=5e-4,atol=2e-5,msg=name)
  check(a['logits'],r['logits'][lo:hi],'row-logits')
  loss=a['loss'].detach().clone();dist.all_reduce(loss);check(loss,r['loss'],'global-loss')
  backward_blocks(model);r['loss'].backward()
  # A check-only aggregate verifies the encoded-input adjoint even when the
  # encoder is replicated and contributions are partitioned across replicas.
  dx=torch.zeros_like(reference.encoded);dx.index_add_(0,a['encoded_ids'],a['encoded'].grad);dist.all_reduce(dx)
  check(dx,reference.encoded.grad,'encoded-input-gradient')
  params=dict(reference.named_parameters())
  for name,p in model.named_parameters():check(p.grad,params[name].grad,name+'-gradient')
  opt.step();ropt.step()
  for name,p in model.named_parameters():check(p,params[name],name+'-AdamW')
  checks.append(dict(label=label,plan=plan,setting=setting,lengths=ls,document_ids=b['document_ids'],loss=float(loss),errors=errors,
   communication=model.communication,compilation=compilation_counts()))
 del a,r,model,reference,opt,ropt,dx
 # Release the last parameter dictionary (otherwise oracle allocations persist).
 del params,p
 if rank==0:print('checked',label,flush=True)
(out/f'check-rank{rank}.json').write_text(json.dumps(checks,indent=2))
b,ls,t,lo,hi=batch('measurement_4096');results=[]
for label in ['auto','manual_document','original_replicated_outer']:
 model,current_policy=initialize(distributed=label=='original_replicated_outer');assert policy==current_policy
 opt=torch.optim.AdamW(model.parameters(),lr=1e-4)
 def step(j):
  opt.zero_grad(set_to_none=True)
  if label=='auto':a=execute_blocks(model,t[lo:hi],ls,planning['selected'],j);backward_blocks(model)
  elif label=='manual_document':a=execute_document(model,t[lo:hi],ls,j);document_backward(model)
  else:a=model.execute(t[lo:hi],ls,HNetPlan('replicated',world),j);model.execute_backward()
  opt.step();return a
 a=step(0);windows=[];torch.cuda.reset_peak_memory_stats()
 for w in range(3):
  dist.barrier();torch.cuda.synchronize();start=time.perf_counter()
  for j in range(2):a=step(1+w*2+j)
  torch.cuda.synchronize();ms=torch.tensor((time.perf_counter()-start)*500,device='cuda');dist.all_reduce(ms,op=dist.ReduceOp.MAX);windows.append(float(ms))
 loss=a['loss'].detach().clone();dist.all_reduce(loss)
 results.append(dict(label=label,windows_ms=windows,final_global_loss=float(loss),peak_allocated=torch.cuda.max_memory_allocated(),
  peak_scope='training only, no oracle',communication=model.communication,compilation=compilation_counts()))
 del a,model,opt
(out/f'bench-rank{rank}.json').write_text(json.dumps(results,indent=2))
if rank==0:
 (out/'result.json').write_text(json.dumps(dict(status='PASS',job=os.environ['SLURM_JOB_ID'],world=world,planning=planning,
  calibration_seconds=calibration_seconds,policy=policy,checks=checks,results=results,snapshot=os.environ['CFP_HNET_SNAPSHOT'],
  scope='three-block LM joint choice; core internal two-node planner not nested; two mixed adjoint checks and two consecutive heldout auto batches'),indent=2))
 print('PASS whole-LM block planning',flush=True)
dist.destroy_process_group()

