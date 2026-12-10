"""One fixed research shape, eager local math, independent calibration/heldout."""
import os,json,time,copy,datetime
from pathlib import Path
import torch
import torch.distributed as dist
from models.hnet_research import ResearchByteHNet,CONFIG,budget
from models.hnet_block import execute_blocks,backward_blocks
from scripts.hnet_block_calibrate import calibrate
from workloads.hnet.load import load_setting
from torch.nn.attention import sdpa_kernel,SDPBackend
sdpa_policy=sdpa_kernel(SDPBackend.MATH);sdpa_policy.__enter__()

rank=int(os.environ['RANK']);world=int(os.environ['WORLD_SIZE']);local=int(os.environ['LOCAL_RANK']);torch.cuda.set_device(local)
from models.hnet_warmup import warm_ema_classes
warm_ema_classes(lambda kind,**data: print(json.dumps(dict(rank=rank,kind=kind,**data),default=str),flush=True) if kind in ('warm_begin','warm_end') else None)
dist.init_process_group('nccl',timeout=datetime.timedelta(seconds=600),device_id=torch.device('cuda',local));torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False
CONFIG=dict(CONFIG,name=CONFIG['name']+'-multidoc',max_tokens=16384,max_doc_bytes=4096,selected_row_core=True,sdpa='MATH')
root=Path(os.environ['CFP_HNET_SNAPSHOT']);active=Path('/opt/cfp-workspace/src/cfp_next/experment');out=active/'runs'/('hnet-mapping-reuse-check-'+os.environ['SLURM_JOB_ID']);out.mkdir(exist_ok=True)
def initialize():
 torch.manual_seed(52);m=ResearchByteHNet().cuda();m.research_configuration=dict(CONFIG,latent_mapping_reuse=True);m.core.latent_mapping_reuse=True;return m
def batch(setting):
 b=load_setting(root/('workloads/hnet/empty_owner_settings.json' if setting=='measurement_two_doc_empty_owner' else 'workloads/hnet/multidoc_settings.json'),setting);ls=b['lengths'].tolist();t=torch.tensor(b['tokens'].astype('int64'),device='cuda')
 assert len(t)<=CONFIG['max_tokens'] and max(ls)<=CONFIG['max_doc_bytes']
 block=(len(t)+world-1)//world;lo=rank*block;hi=min(len(t),lo+block)
 return b,ls,t,lo,hi
def phase(message):
 torch.cuda.synchronize();print(f'rank={rank} phase={message}',flush=True)
# First numerical path independent of the later calibration; same two complete
# docs and persistent AdamW on DRD then RDR. All per-layer params/pad must be checked.
checks=[];model=initialize();reference=initialize();opt=torch.optim.AdamW(model.parameters(),lr=1e-4);ropt=torch.optim.AdamW(reference.parameters(),lr=1e-4)
for invocation,setting in enumerate(['measurement_fourdoc_0','measurement_fourdoc_1','measurement_two_doc_empty_owner']):
 b,ls,t,lo,hi=batch(setting);opt.zero_grad(set_to_none=True);ropt.zero_grad(set_to_none=True);torch.cuda.reset_peak_memory_stats()
 torch.cuda.synchronize();start=time.perf_counter()
 phase('distributed_forward_begin '+setting)
 a=execute_blocks(model,t[lo:hi],ls,dict(encoder='document',core='selected_row',decoder='document'),invocation)
 phase('distributed_forward_end_serial_begin '+setting)
 core_record=model.block_record[-1];doc_ids=model.block_record[0].doc_ids;prob=core_record['probabilities']
 if len(prob):prob.retain_grad()
 r=reference(t,ls);r['core']['boundary_prob'].retain_grad();errors=[]
 phase('serial_forward_end '+setting)
 def check(x,y,name):
  assert x is not None and y is not None,name
  x=x.detach();y=y.detach();diff=x-y
  errors.append(dict(name=name,max_abs=float(diff.abs().max()),relative_l2=float(diff.norm()/y.norm().clamp(min=1e-12)),reference_norm=float(y.norm())))
  torch.testing.assert_close(x,y,rtol=5e-4,atol=2e-5,msg=name)
 if len(prob):check(prob,r['core']['boundary_prob'][doc_ids],'owner-boundary-probabilities')
 check(a['logits'],r['logits'][lo:hi],'row-logits');loss=a['loss'].detach().clone();dist.all_reduce(loss);check(loss,r['loss'],'global-loss')
 phase('distributed_backward_begin '+setting)
 backward_blocks(model);phase('distributed_backward_end_serial_begin '+setting);r['loss'].backward();phase('serial_backward_end '+setting)
 if len(prob):check(prob.grad,r['core']['boundary_prob'].grad[doc_ids],'owner-probability-gradient')
 dx=torch.zeros_like(reference.encoded);dx.index_add_(0,a['encoded_ids'],a['encoded'].grad);dist.all_reduce(dx);check(dx,reference.encoded.grad,'encoded-gradient')
 params=dict(reference.named_parameters())
 for name,p in model.named_parameters():check(p.grad,params[name].grad,name+'-gradient')
 # Same parameter state, separate full-document calls verify reset boundary.
 offset=0
 for doc,n in enumerate(ls):
  standalone=reference(t[offset:offset+n],[n]);check(standalone['logits'],r['logits'][offset:offset+n],f'doc{doc}-reset-logits');offset+=n;del standalone
 reference.encoded=None
 norms=dict(pad=float(model.core.latent.pad_dimension.grad.norm()),latent_layers=[sum(p.grad.square().sum().item() for p in layer.parameters())**.5 for layer in model.core.latent.layers])
 assert norms['pad']>0 and all(v>0 for v in norms['latent_layers'])
 opt.step();ropt.step()
 for name,p in model.named_parameters():check(p,params[name],name+'-AdamW')
 torch.cuda.synchronize();elapsed=time.perf_counter()-start
 protocol=model.communication['core_internal']['latent_protocol_counts']
 assert protocol['counts_calls']==protocol['ids_calls']==protocol['distinct_mapping_objects']==1 and protocol['value_calls']==protocol['adjoint_calls']==6
 checks.append(dict(setting=setting,plan=dict(encoder='document',core='selected_row',decoder='document'),lengths=ls,document_ids=b['document_ids'],errors=errors,gradient_norms=norms,communication=model.communication,seconds_including_serial=elapsed,peak_allocated=torch.cuda.max_memory_allocated()))
 if rank==0:print('checked',setting,'pad_grad',norms['pad'],flush=True)
 del a,r,dx,params,core_record,prob
(out/f'check-rank{rank}.json').write_text(json.dumps(checks,indent=2));del model,reference,opt,ropt,p

(out/f'rank{rank}.json').write_text(json.dumps(dict(status='PASS',checks=checks,scope='Two4doc packs then2doc emptyowner,continuous updates,invocation-local map reuse'),indent=2))
if rank==0:print('EMPTY_OWNER_PASS',out,flush=True)
dist.destroy_process_group()
