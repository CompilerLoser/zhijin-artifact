import os,json,datetime,time
from pathlib import Path
import torch
import torch.distributed as dist
from models.hnet_lm import ByteHNet
from models.hnet_distributed import HNetPlan
from models.hnet_scan import IDENTITY
from models.hnet_training import compile_latent,compilation_counts,lm_budget
from workloads.hnet.load import load_setting
rank=int(os.environ['RANK']);world=int(os.environ['WORLD_SIZE']);local=int(os.environ['LOCAL_RANK']);torch.cuda.set_device(local)
dist.init_process_group('nccl',timeout=datetime.timedelta(seconds=840 if os.environ.get('CFP_HNET_COMPILE')=='1' else 420),device_id=torch.device('cuda',local))
torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False;torch.set_float32_matmul_precision('highest')
root=Path(__file__).resolve().parents[1];out=root/'runs'/('hnet-lm-multi-'+os.environ['SLURM_JOB_ID']);out.mkdir(exist_ok=True)
torch.manual_seed(52);model=ByteHNet(distributed=True).cuda();reference=ByteHNet().cuda();reference.load_state_dict(model.state_dict())
policy=compile_latent(model.core) if os.environ.get('CFP_HNET_COMPILE')=='1' else 'eager'
opt=torch.optim.AdamW(model.parameters(),lr=1e-4);ropt=torch.optim.AdamW(reference.parameters(),lr=1e-4)
plan=HNetPlan('grouped',world,kernel_identity=IDENTITY);calls=[]
budget=lm_budget(4096,sum(p.numel() for p in model.parameters()));assert budget['estimated_bytes']<8*1024**3
for invocation,setting in enumerate(['calibration_4096','measurement_2048']):
 batch=load_setting(root/'workloads/hnet/settings.json',setting);lengths=batch['lengths'].tolist();tokens=torch.tensor(batch['tokens'].astype('int64'),device='cuda');n=len(tokens);assert n<=budget['max_tokens']
 block=(n+world-1)//world;lo=rank*block;hi=min(n,lo+block)
 opt.zero_grad(set_to_none=True);ropt.zero_grad(set_to_none=True);torch.cuda.reset_peak_memory_stats();torch.cuda.synchronize();start=time.perf_counter()
 a=model.execute(tokens[lo:hi],lengths,plan,invocation);b=reference(tokens,lengths)
 errors=[]
 def check(x,y,name):
  assert x is not None and y is not None,name
  x=x.detach();y=y.detach();v=dict(name=name,max_abs=float((x-y).abs().max()),relative_l2=float((x-y).norm()/y.norm().clamp(min=1e-12)));errors.append(v)
  if not torch.allclose(x,y,rtol=5e-4,atol=2e-5):
   (out/f'failure-rank{rank}.json').write_text(json.dumps(dict(invocation=invocation,error=v),indent=2))
  torch.testing.assert_close(x,y,rtol=5e-4,atol=2e-5,msg=name)
 check(a['logits'],b['logits'][lo:hi],'logits');loss=a['loss'].detach().clone();dist.all_reduce(loss);check(loss,b['loss'],'global-loss')
 model.execute_backward();b['loss'].backward();check(model.encoded.grad[lo:hi],reference.encoded.grad[lo:hi],'encoder-output-gradient')
 params=dict(reference.named_parameters())
 for name,p in model.named_parameters():check(p.grad,params[name].grad,name+'-gradient')
 opt.step();ropt.step()
 for name,p in model.named_parameters():check(p,params[name],name+'-AdamW')
 torch.cuda.synchronize();elapsed=time.perf_counter()-start
 calls.append(dict(setting=setting,lengths=lengths,document_ids=batch['document_ids'],selected_counts=a['core']['selected_counts'],loss=float(loss),errors=errors,
  compile_and_validation_seconds=elapsed,compilation=compilation_counts(),peak_allocated=torch.cuda.max_memory_allocated(),peak_reserved=torch.cuda.max_memory_reserved(),peak_scope='validation includes simultaneous serial oracle; not training-only peak',communication=model.communication))
 print(json.dumps(dict(rank=rank,invocation=invocation,status='PASS',compile_policy=policy,seconds=elapsed,graphs=compilation_counts())),flush=True)
(out/f'rank{rank}.json').write_text(json.dumps(dict(status='PASS',calls=calls),indent=2))
if rank==0:
 record=dict(status='PASS',world=world,job=os.environ['SLURM_JOB_ID'],policy=policy,reference_policy='eager latent, same official IEEE scan/Mamba',calls=calls,budget=budget,
  snapshot=os.environ['CFP_HNET_SNAPSHOT'],scope='two real document settings, persistent optimizer; one FP32 whole-LM SUM bucket; replicated outer stages, row core')
 (out/'result.json').write_text(json.dumps(record,indent=2))
dist.destroy_process_group()
