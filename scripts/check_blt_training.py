"""Tiny full BLT training correctness; real bytes, artificial patches, no speed claim."""
import copy,hashlib,json,os
from pathlib import Path
import torch
import torch.distributed as dist
from models.blt_reference import BLTCore,next_byte_loss
from models.blt_distributed import BLTCross,metadata
from workloads.blt.load import load_setting
from cfp.runtime.blt import Plan,row_ids,forward,backward
from cfp.runtime.blt_training import train_step

dist.init_process_group('nccl');torch.cuda.set_device(int(os.environ['LOCAL_RANK']));torch.set_num_threads(1)
rank=dist.get_rank();world=dist.get_world_size();device='cuda'

def metric(a,b):
 d=(a.detach()-b.detach()).float();norm=float(b.detach().float().norm())
 return dict(abs=float(d.abs().max()) if d.numel() else 0.,rel=float(d.norm())/max(norm,1e-12),reference_norm=norm)

# Focused reproduction of prior decoder-single-key AdamW amplification; not a sweep.
torch.manual_seed(340);m=BLTCross('decoder').cuda();ref=copy.deepcopy(m)
torch.manual_seed(800);meta=metadata([12],[[1,12]],'decoder',None,device)
s=torch.randn(2,16,device=device,requires_grad=True);q=torch.randn(12,16,device=device,requires_grad=True)
sids=row_ids(2,device);ids=row_ids(12,device);y=ref(s,q,meta)
r=forward(Plan('flat','decoder',None),m,s.detach()[sids],q.detach()[ids],meta)
cot=torch.sin(torch.arange(y.numel(),device=device).reshape_as(y)*.19)/y.numel()
(y*cot).sum().backward();backward(r,m,cot[ids])
diagnosis={name:metric(p.grad,rp.grad) for (name,p),rp in zip(m.named_parameters(),ref.parameters())}
torch.optim.AdamW(m.parameters(),lr=.001,eps=1e-8,weight_decay=.01).step();torch.optim.AdamW(ref.parameters(),lr=.001,eps=1e-8,weight_decay=.01).step()
for (name,p),rp in zip(m.named_parameters(),ref.parameters()):diagnosis[name]['update_abs']=metric(p,rp)['abs']


def fixture(n,size):
 out=[1]
 while n:take=min(n,size);out.append(take);n-=take
 return out

reports=[]
for organization in ['flat','grouped']:
 torch.manual_seed(701);model=BLTCore(encoder_window=2,decoder_window=2).cuda();serial=copy.deepcopy(model)
 opt=torch.optim.AdamW(model.parameters(),lr=.001,eps=1e-5,weight_decay=.01)
 ropt=torch.optim.AdamW(serial.parameters(),lr=.001,eps=1e-5,weight_decay=.01)
 for case,(name,size) in enumerate([('calibration_4096',32),('measurement_2048',23)]):
  batch=load_setting('workloads/blt/settings.json',name);lengths=batch['lengths'].tolist()
  tokens=torch.tensor(batch['tokens'].astype('int64'),device=device);patches=[fixture(n,size) for n in lengths];ids=row_ids(len(tokens),device)
  saved=[]
  def hook(module,args,output):output.retain_grad();saved.append(output)
  handle=serial.encoder.register_forward_hook(hook);ropt.zero_grad(set_to_none=True)
  full=serial(tokens,lengths,patches)['logits'];loss=next_byte_loss(full,tokens,lengths);loss.backward();handle.remove()
  result=train_step(model,opt,tokens[ids],lengths,patches,(organization,organization))
  hgrad=torch.cat([x.grad for x in saved]);errors=dict(logits=metric(result['logits'],full[ids]),loss_abs=abs(float(result['loss'])-float(loss.detach())),encoder_hidden_grad=metric(result['encoder_hidden_grad'],hgrad[ids]))
  param_errors={name:metric(p.grad,rp.grad) for (name,p),rp in zip(model.named_parameters(),serial.parameters())}
  errors['parameters']=param_errors
  gd=torch.cat([p.grad.flatten() for p in model.parameters()]);gr=torch.cat([p.grad.flatten() for p in serial.parameters()]);errors['all_gradients']=metric(gd,gr)
  errors['near_zero_parameters']=[name for name,v in param_errors.items() if v['reference_norm']<1e-7]
  assert errors['logits']['abs']<3e-5 and errors['loss_abs']<3e-6,errors
  assert errors['encoder_hidden_grad']['abs']<3e-5 and errors['all_gradients']['rel']<3e-4,errors
  assert all(v['abs']<3e-5 for v in param_errors.values()),errors
  opt.step();ropt.step()
  errors['adamw_abs']=max(metric(p,rp)['abs'] for p,rp in zip(model.parameters(),serial.parameters()))
  assert errors['adamw_abs']<3e-5,errors
  rows=[None]*world;dist.all_gather_object(rows,dict(rank=rank,errors=errors,communication=result['stats']))
  if rank==0:
   reports.append(dict(organization=organization,case=case,setting=name,document_ids=batch['document_ids'],lengths=lengths,patch_counts=list(map(len,patches)),artificial_fixture=f'first1 then <={size}; includes next-token slot; NOT entropy',loss=float(loss.detach()),ranks=rows));print(organization,name,'passed',flush=True)
if rank==0:
 out=Path(f'runs/blt-distributed-training-{world}gpu-{os.environ.get("SLURM_JOB_ID","manual")}');out.mkdir(parents=True,exist_ok=True)
 result=dict(status='passed',world=world,scope='complete tiny BLT logits/next-byte loss/all gradients/AdamW; replicated ordinary blocks; artificial patches; no performance claim',adamw=dict(lr=.001,eps=1e-5,weight_decay=.01),prior_default_eps_diagnosis=diagnosis,cases=reports,code_sha256={p:hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in ['models/blt_reference.py','models/blt_distributed.py','cfp/runtime/blt.py','cfp/runtime/blt_training.py','scripts/check_blt_training.py','cfp/runtime/transport.py']})
 (out/'result.json').write_text(json.dumps(result,indent=2)+'\n');print(out,flush=True)
dist.destroy_process_group()
