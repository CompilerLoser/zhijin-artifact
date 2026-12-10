import os,json,datetime,hashlib
from pathlib import Path
import torch
import torch.distributed as dist
from models.hnet_lm import ByteHNet
from models.hnet_distributed import HNetPlan
from models.hnet_scan import IDENTITY
from workloads.hnet.load import load_setting
rank=int(os.environ['RANK']);world=int(os.environ['WORLD_SIZE']);local=int(os.environ['LOCAL_RANK']);torch.cuda.set_device(local)
dist.init_process_group('nccl',timeout=datetime.timedelta(seconds=300),device_id=torch.device('cuda',local));torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False
root=Path(__file__).resolve().parents[1];out=root/'runs'/('hnet-lm-'+os.environ['SLURM_JOB_ID']);out.mkdir(exist_ok=True)
batch=load_setting(root/'workloads/hnet/settings.json','calibration_4096');lengths=batch['lengths'].tolist();tokens=torch.tensor(batch['tokens'].astype('int64'),device='cuda');n=len(tokens)
block=(n+world-1)//world;lo=rank*block;hi=min(n,lo+block)
torch.manual_seed(52);model=ByteHNet(distributed=True).cuda();reference=ByteHNet().cuda();reference.load_state_dict(model.state_dict())
opt=torch.optim.AdamW(model.parameters(),lr=1e-4);ropt=torch.optim.AdamW(reference.parameters(),lr=1e-4)
plan=HNetPlan('grouped',world,kernel_identity=IDENTITY)
a=model.execute(tokens[lo:hi],lengths,plan);b=reference(tokens,lengths)
errors=[]
def check(x,y,name):
 assert x is not None and y is not None,name
 errors.append(dict(name=name,max_abs=float((x-y).abs().max()),relative_l2=float((x-y).norm()/y.norm().clamp(min=1e-12))))
 assert torch.isfinite(x).all(),name
 torch.testing.assert_close(x,y,rtol=5e-4,atol=2e-5,msg=name)
check(a['logits'],b['logits'][lo:hi],'logits')
loss=a['loss'].detach().clone();dist.all_reduce(loss);check(loss,b['loss'],'global-next-byte-plus-aux-loss')
model.execute_backward();b['loss'].backward()
check(model.encoded.grad[lo:hi],reference.encoded.grad[lo:hi],'encoder-output-gradient')
params=dict(reference.named_parameters())
for name,p in model.named_parameters():check(p.grad,params[name].grad,name+'-gradient')
router=[float(model.core.q_proj_layer.weight.grad.norm()),float(model.core.k_proj_layer.weight.grad.norm())];assert min(router)>0
opt.step();ropt.step()
for name,p in model.named_parameters():check(p,params[name],name+'-AdamW')
(out/f'rank{rank}.json').write_text(json.dumps(dict(status='PASS',errors=errors,communication=model.communication),indent=2))
if rank==0:
 record=dict(status='PASS',job=os.environ['SLURM_JOB_ID'],world=world,loss=float(loss),selected_counts=a['core']['selected_counts'],router_gradient_norms=router,
  setting='calibration_4096',lengths=lengths,document_ids=batch['document_ids'],kernel=IDENTITY,parameters=sum(p.numel() for p in model.parameters()),
  scope='tiny width16 m1/T1/m1 byte LM. Official pinned Mamba2 outer stages (state16,expand2,head16,torch per-doc causal conv fallback), byte embedding/head, within-document next-byte CE + .01 router aux, FP32 AdamW.',
  layout='Replicated outer encoder/decoder/head, row-sharded dynamic core. Explicit token entry and core-output replication/reverse. Correctness starting point, not fully optimized LM throughput.',
  errors=errors,source_sha256={name:hashlib.sha256((root/name).read_bytes()).hexdigest() for name in ['models/hnet_lm.py','models/hnet_scan.py','models/hnet_distributed.py','scripts/check_hnet_lm.py']})
 (out/'result.json').write_text(json.dumps(record,indent=2));print(json.dumps(dict(status='PASS',job=os.environ['SLURM_JOB_ID'],loss=float(loss))),flush=True)
dist.destroy_process_group()
