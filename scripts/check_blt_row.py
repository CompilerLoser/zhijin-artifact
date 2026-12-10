"""New row-byte BLT only: correctness then tiny same-kernel wall-time diagnostic."""
import copy,hashlib,json,os,time
from pathlib import Path
import torch
import torch.distributed as dist
from models.blt_reference import BLTCore,next_byte_loss
from workloads.blt.load import load_setting
from cfp.runtime.blt import row_ids
from cfp.runtime.blt_row import train_step

dist.init_process_group('nccl');torch.cuda.set_device(int(os.environ['LOCAL_RANK']));torch.set_num_threads(1)
rank=dist.get_rank();world=dist.get_world_size();device='cuda'

def metric(a,b):
 d=(a.detach()-b.detach()).float();norm=float(b.detach().float().norm())
 return dict(abs=float(d.abs().max()) if d.numel() else 0.,rel=float(d.norm())/max(norm,1e-12),reference_norm=norm)
def fixture(n,size):
 out=[1]
 while n:take=min(n,size);out.append(take);n-=take
 return out

data=[]
for name,size in [('calibration_4096',32),('measurement_2048',23)]:
 b=load_setting('workloads/blt/settings.json',name);lengths=b['lengths'].tolist();tokens=torch.tensor(b['tokens'].astype('int64'),device=device)
 data.append((name,b,tokens,lengths,[fixture(n,size) for n in lengths]))
reports=[]
for organization in ['flat','grouped']:
 torch.manual_seed(701);model=BLTCore(encoder_window=2,decoder_window=2).cuda();serial=copy.deepcopy(model)
 opt=torch.optim.AdamW(model.parameters(),lr=.001,eps=1e-5,weight_decay=.01);ropt=torch.optim.AdamW(serial.parameters(),lr=.001,eps=1e-5,weight_decay=.01)
 for case,(name,b,tokens,lengths,patches) in enumerate(data):
  ids=row_ids(len(tokens),device);hidden=[];embeds=[]
  def hh(m,a,o):o.retain_grad();hidden.append(o)
  def eh(m,a,o):o.retain_grad();embeds.append(o)
  h1=serial.encoder.register_forward_hook(hh);h2=serial.embedding.register_forward_hook(eh)
  ropt.zero_grad(set_to_none=True);full=serial(tokens,lengths,patches)['logits'];loss=next_byte_loss(full,tokens,lengths);loss.backward();h1.remove();h2.remove()
  r=train_step(model,opt,tokens[ids],lengths,patches,(organization,organization))
  errors=dict(logits=metric(r['logits'],full[ids]),loss_abs=abs(float(r['loss'])-float(loss.detach())),encoder_hidden=metric(r['encoder_hidden_grad'],torch.cat([h.grad for h in hidden])[ids]),embedding_input=metric(r['embedding_input_grad'],torch.cat([h.grad for h in embeds])[ids]))
  errors['parameters']={name:metric(p.grad,q.grad) for (name,p),q in zip(model.named_parameters(),serial.parameters())}
  errors['all_gradients']=metric(torch.cat([p.grad.flatten() for p in model.parameters()]),torch.cat([p.grad.flatten() for p in serial.parameters()]))
  assert errors['logits']['abs']<3e-5 and errors['loss_abs']<3e-6,errors
  assert errors['all_gradients']['rel']<3e-4 and all(v['abs']<3e-5 for v in errors['parameters'].values()),errors
  assert errors['embedding_input']['abs']<3e-5 and errors['encoder_hidden']['abs']<3e-5,errors
  opt.step();ropt.step();errors['adamw_abs']=max(metric(p,q)['abs'] for p,q in zip(model.parameters(),serial.parameters()));assert errors['adamw_abs']<3e-5,errors
  rows=[None]*world;dist.all_gather_object(rows,dict(rank=rank,errors=errors,communication=r['stats']))
  if rank==0:reports.append(dict(organization=organization,case=case,setting=name,lengths=lengths,patch_counts=list(map(len,patches)),ranks=rows));print(organization,name,'row passed',flush=True)
# Same row numerical kernels for both choices, complete step including optimizer.
models={};opts={}
for org in ['flat','grouped']:
 torch.manual_seed(991);models[org]=BLTCore(encoder_window=2,decoder_window=2).cuda();opts[org]=torch.optim.AdamW(models[org].parameters(),lr=.001,eps=1e-5,weight_decay=.01)
name,b,tokens,lengths,patches=data[0];ids=row_ids(len(tokens),device)
for org in models:r=train_step(models[org],opts[org],tokens[ids],lengths,patches,(org,org));opts[org].step()
timings=[]
for repeat in range(3):
 for org in (['flat','grouped'] if repeat%2==0 else ['grouped','flat']):
  dist.barrier();torch.cuda.synchronize();start=time.perf_counter()
  r=train_step(models[org],opts[org],tokens[ids],lengths,patches,(org,org));opts[org].step();torch.cuda.synchronize()
  elapsed=(time.perf_counter()-start)*1000;rows=[None]*world;dist.all_gather_object(rows,elapsed)
  if rank==0:timings.append(dict(organization=org,repeat=repeat,per_rank_ms=rows,max_rank_ms=max(rows)))
# Separate small calibration fixture, not either correctness/step-timing batch.
# Prefixes are only semantic calibration input, NOT complete-document dataset.
cal_lengths=[96,80];cal_patches=[fixture(n,13) for n in cal_lengths]
cal_tokens=torch.cat([data[0][2][:96],data[0][2][data[0][3][0]:data[0][3][0]+80]])
cal_ids=row_ids(176,device);profiles={}
for org in ['flat','grouped']:
 r=train_step(models[org],opts[org],cal_tokens[cal_ids],cal_lengths,cal_patches,(org,org),profile=True);opts[org].step()
 r=train_step(models[org],opts[org],cal_tokens[cal_ids],cal_lengths,cal_patches,(org,org),profile=True);opts[org].step()
 rows=[None]*world;dist.all_gather_object(rows,r['profile_ms'])
 if rank==0:profiles[org]=dict(per_rank_ms=rows,max_rank_ms={side:max(x[side] for x in rows) for side in ['encoder_cross','decoder_cross']})
if rank==0:
 out=Path(f'runs/blt-distributed-row-{world}gpu-{os.environ.get("SLURM_JOB_ID","manual")}');out.mkdir(parents=True,exist_ok=True)
 result=dict(status='passed',world=world,scope='row encoder+decoder; replicated global patches only; artificial metadata; small diagnostic NOT representative performance',cases=reports,step_timings=timings,calibration=dict(lengths=cal_lengths,patches=cal_patches,source='two real-document prefixes only; artificial boundaries; separate from tested complete documents',cross_profiles=profiles),optimizer=dict(lr=.001,eps=1e-5,weight_decay=.01),code_sha256={p:hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in ['models/blt_reference.py','models/blt_row.py','cfp/runtime/blt_row.py','cfp/runtime/blt.py','cfp/runtime/transport.py','scripts/check_blt_row.py']})
 (out/'result.json').write_text(json.dumps(result,indent=2)+'\n');print(out,flush=True)
dist.destroy_process_group()
