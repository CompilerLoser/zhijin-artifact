"""One mixed-plan replay on held-out real bytes/artificial patches; no sweep."""
import copy,json,os,hashlib
from pathlib import Path
import torch
import torch.distributed as dist
from models.blt_reference import BLTCore,next_byte_loss
from cfp.runtime.blt import row_ids
from cfp.runtime.blt_row import train_step
from workloads.blt.load import load_setting

dist.init_process_group('nccl');torch.cuda.set_device(int(os.environ['LOCAL_RANK']));torch.set_num_threads(1)
plan=json.load(open('runs/blt-distributed-row-profile/plan2.json'))['executable_plan'];assert plan['world']==dist.get_world_size()
b=load_setting('workloads/blt/settings.json','measurement_2048');lengths=b['lengths'].tolist();tokens=torch.tensor(b['tokens'].astype('int64'),device='cuda');ids=row_ids(len(tokens),'cuda')
patches=[[1]+[23]*60+[18]];assert sum(patches[0])==len(tokens)+1
torch.manual_seed(991);model=BLTCore(encoder_window=plan['window'],decoder_window=plan['window']).cuda();ref=copy.deepcopy(model)
opt=torch.optim.AdamW(model.parameters(),lr=.001,eps=1e-5,weight_decay=.01);ropt=torch.optim.AdamW(ref.parameters(),lr=.001,eps=1e-5,weight_decay=.01)
y=ref(tokens,lengths,patches)['logits'];loss=next_byte_loss(y,tokens,lengths);loss.backward()
r=train_step(model,opt,tokens[ids],lengths,patches,tuple(plan['organizations']))
a=torch.cat([p.grad.flatten() for p in model.parameters()]);bgrad=torch.cat([p.grad.flatten() for p in ref.parameters()])
errors=dict(logits_abs=float((r['logits']-y.detach()[ids]).abs().max()),loss_abs=abs(float(r['loss'])-float(loss.detach())),gradient_abs=float((a-bgrad).abs().max()),gradient_rel=float((a-bgrad).norm()/bgrad.norm()))
opt.step();ropt.step();errors['adamw_abs']=max(float((p.detach()-q.detach()).abs().max()) for p,q in zip(model.parameters(),ref.parameters()))
assert errors['logits_abs']<3e-5 and errors['loss_abs']<3e-6 and errors['gradient_rel']<3e-4 and errors['adamw_abs']<3e-5,errors
rows=[None]*dist.get_world_size();dist.all_gather_object(rows,errors)
if dist.get_rank()==0:
 out=Path(f'runs/blt-distributed-row-plan-{os.environ["SLURM_JOB_ID"]}');out.mkdir(parents=True,exist_ok=True)
 (out/'result.json').write_text(json.dumps(dict(status='passed',plan=plan,setting='measurement_2048',patches=patches,scope='single executable mixed-plan correctness replay; artificial patches; not speed/optimality proof',errors=rows),indent=2)+'\n');print(out,flush=True)
dist.destroy_process_group()
