import os,json,datetime,time
from pathlib import Path
import torch
import torch.distributed as dist
from models.hnet_lm import ByteHNet
from models.hnet_document import execute_document,document_backward
from models.hnet_training import compile_latent,compilation_counts,lm_budget
from workloads.hnet.load import load_setting
rank=int(os.environ['RANK']);world=int(os.environ['WORLD_SIZE']);local=int(os.environ['LOCAL_RANK']);torch.cuda.set_device(local)
dist.init_process_group('nccl',timeout=datetime.timedelta(seconds=420),device_id=torch.device('cuda',local));torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False
root=Path(__file__).resolve().parents[1];out=root/'runs'/('hnet-document-'+os.environ['SLURM_JOB_ID']);out.mkdir(exist_ok=True)
torch.manual_seed(52);model=ByteHNet().cuda();reference=ByteHNet().cuda();reference.load_state_dict(model.state_dict())
policy=compile_latent(model.core) if os.environ.get('CFP_HNET_COMPILE')=='1' else 'eager'
opt=torch.optim.AdamW(model.parameters(),lr=1e-4);ropt=torch.optim.AdamW(reference.parameters(),lr=1e-4);calls=[]
for invocation,setting in enumerate(['calibration_4096','measurement_2048']):
 b=load_setting(root/'workloads/hnet/settings.json',setting);lengths=b['lengths'].tolist();tokens=torch.tensor(b['tokens'].astype('int64'),device='cuda');n=len(tokens);block=(n+world-1)//world;lo=rank*block;hi=min(n,lo+block)
 opt.zero_grad(set_to_none=True);ropt.zero_grad(set_to_none=True)
 a=execute_document(model,tokens[lo:hi],lengths,invocation);r=reference(tokens,lengths);errors=[]
 def check(x,y,name):
  assert x is not None and y is not None,name
  x=x.detach();y=y.detach();errors.append(dict(name=name,max_abs=float((x-y).abs().max()),relative_l2=float((x-y).norm()/y.norm().clamp(min=1e-12))))
  torch.testing.assert_close(x,y,rtol=5e-4,atol=2e-5,msg=name)
 check(a['logits'],r['logits'][lo:hi],'logits');loss=a['loss'].detach().clone();dist.all_reduce(loss);check(loss,r['loss'],'global-loss')
 document_backward(model);r['loss'].backward();params=dict(reference.named_parameters())
 for name,p in model.named_parameters():check(p.grad,params[name].grad,name+'-gradient')
 opt.step();ropt.step()
 for name,p in model.named_parameters():check(p,params[name],name+'-AdamW')
 calls.append(dict(setting=setting,lengths=lengths,loss=float(loss),errors=errors,communication=model.communication,compilation=compilation_counts()))
(out/f'rank{rank}.json').write_text(json.dumps(dict(status='PASS',calls=calls),indent=2))
if rank==0:
 (out/'result.json').write_text(json.dumps(dict(status='PASS',job=os.environ['SLURM_JOB_ID'],world=world,policy=policy,calls=calls,snapshot=os.environ['CFP_HNET_SNAPSHOT']),indent=2));print('PASS manual document LM',flush=True)
dist.destroy_process_group()
