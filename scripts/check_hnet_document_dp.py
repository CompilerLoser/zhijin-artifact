"""Two independent serial-reference updates for direct DP global objective."""
import os,json,datetime
from pathlib import Path
import torch
import torch.distributed as dist
from torch.nn.attention import sdpa_kernel,SDPBackend
from models.hnet_research import ResearchByteHNet
from models.hnet_document_dp import assign_documents,forward,backward
from models.hnet_warmup import warm_ema_classes
from workloads.hnet.load import load_setting
rank=int(os.environ['RANK']);world=int(os.environ['WORLD_SIZE']);torch.cuda.set_device(int(os.environ['LOCAL_RANK']));torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False
root=Path(os.environ['CFP_HNET_SNAPSHOT']);out=Path('/opt/cfp-workspace/src/cfp_next/experment/runs')/('hnet-dp-check-'+os.environ['SLURM_JOB_ID']);out.mkdir(exist_ok=True)
with sdpa_kernel(SDPBackend.MATH):
 warm_ema_classes(lambda *a,**k:None);dist.init_process_group('nccl',timeout=datetime.timedelta(seconds=420),device_id=torch.device('cuda',torch.cuda.current_device()))
 torch.manual_seed(52);model=ResearchByteHNet().cuda();torch.manual_seed(52);oracle=ResearchByteHNet().cuda();opt=torch.optim.AdamW(model.parameters(),lr=1e-4);ropt=torch.optim.AdamW(oracle.parameters(),lr=1e-4);checks=[]
 for step,name in enumerate(['measurement_fourdoc_0','measurement_fourdoc_1']):
  b=load_setting(root/'workloads/hnet/multidoc_settings.json',name);ls=b['lengths'].tolist();t=torch.tensor(b['tokens'].astype('int64'),device='cuda');owners=assign_documents(ls,world,'balanced',b['document_ids']);own=[i for i,r in enumerate(owners) if r==rank];offsets=b['offsets'];ids=torch.cat([torch.arange(int(offsets[i]),int(offsets[i+1]),device='cuda') for i in own]);lens=[ls[i] for i in own]
  opt.zero_grad(set_to_none=True);ropt.zero_grad(set_to_none=True);a=forward(model,t[ids],lens,ls);r=oracle(t,ls);a['core']['boundary_prob'].retain_grad();r['core']['boundary_prob'].retain_grad();errors=[]
  def check(x,y,name):
   delta=x.detach()-y.detach();errors.append(dict(name=name,max_abs=float(delta.abs().max()),relative_l2=float(delta.norm()/y.detach().norm().clamp(min=1e-12))))
   torch.testing.assert_close(x,y,atol=2e-5,rtol=5e-4,msg=name)
  check(a['logits'],r['logits'][ids],'logits');loss=a['global_contribution_loss'].detach().clone();dist.all_reduce(loss);check(loss,r['loss'],'global-loss')
  backward(model,a);r['loss'].backward();check(model.encoded.grad,oracle.encoded.grad[ids],'encoded-gradient');check(a['core']['boundary_prob'].grad,r['core']['boundary_prob'].grad[ids],'probability-gradient')
  params=dict(oracle.named_parameters())
  for n,p in model.named_parameters():check(p.grad,params[n].grad,n+'-gradient')
  opt.step();ropt.step()
  for n,p in model.named_parameters():check(p,params[n],n+'-AdamW')
  checks.append(dict(step=step,setting=name,lengths=ls,owners=owners,own_docs=own,errors=errors,communication=a['dp_communication']));print('checked',rank,name,flush=True)
 (out/f'rank{rank}.json').write_text(json.dumps(dict(status='PASS',checks=checks),indent=2));dist.destroy_process_group()
if rank==0:print('DP_CHECK_PASS',out,flush=True)
