"""One fixed research shape, eager local math, independent calibration/heldout."""
import os,json,time,copy,datetime
from pathlib import Path
import torch
import torch.distributed as dist
from models.hnet_research import ResearchByteHNet,CONFIG,budget
from models.hnet_block import execute_blocks,backward_blocks
from scripts.hnet_block_calibrate import calibrate
from workloads.hnet.load import load_setting

rank=int(os.environ['RANK']);world=int(os.environ['WORLD_SIZE']);local=int(os.environ['LOCAL_RANK']);torch.cuda.set_device(local)
dist.init_process_group('nccl',timeout=datetime.timedelta(seconds=600),device_id=torch.device('cuda',local));torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False
CONFIG=dict(CONFIG,name=CONFIG['name']+'-multidoc',max_tokens=16384,max_doc_bytes=4096)
root=Path(os.environ['CFP_HNET_SNAPSHOT']);active=Path('/opt/cfp-workspace/src/cfp_next/experment');out=active/'runs'/('hnet-multidoc-'+os.environ['SLURM_JOB_ID']);out.mkdir(exist_ok=True)
def initialize():
 torch.manual_seed(52);m=ResearchByteHNet().cuda();m.research_configuration=dict(CONFIG);return m
def batch(setting):
 b=load_setting(root/'workloads/hnet/multidoc_settings.json',setting);ls=b['lengths'].tolist();t=torch.tensor(b['tokens'].astype('int64'),device='cuda')
 assert len(t)<=CONFIG['max_tokens'] and max(ls)<=CONFIG['max_doc_bytes']
 block=(len(t)+world-1)//world;lo=rank*block;hi=min(len(t),lo+block)
 return b,ls,t,lo,hi
def phase(message):
 torch.cuda.synchronize();print(f'rank={rank} phase={message}',flush=True)
# First numerical path independent of the later calibration; same two complete
# docs and persistent AdamW on DRD then RDR. All per-layer params/pad must be checked.
checks=[];model=initialize();reference=initialize();opt=torch.optim.AdamW(model.parameters(),lr=1e-4);ropt=torch.optim.AdamW(reference.parameters(),lr=1e-4)
for invocation,setting in enumerate(['measurement_fourdoc_0','measurement_fourdoc_1']):
 b,ls,t,lo,hi=batch(setting);opt.zero_grad(set_to_none=True);ropt.zero_grad(set_to_none=True);torch.cuda.reset_peak_memory_stats()
 torch.cuda.synchronize();start=time.perf_counter()
 phase('distributed_forward_begin '+setting)
 a=execute_blocks(model,t[lo:hi],ls,([dict(encoder='document',core='replicated',decoder='document'),dict(encoder='replicated',core='document',decoder='replicated')][invocation]),invocation)
 phase('distributed_forward_end_serial_begin '+setting)
 r=reference(t,ls);errors=[]
 phase('serial_forward_end '+setting)
 def check(x,y,name):
  assert x is not None and y is not None,name
  x=x.detach();y=y.detach();diff=x-y
  errors.append(dict(name=name,max_abs=float(diff.abs().max()),relative_l2=float(diff.norm()/y.norm().clamp(min=1e-12)),reference_norm=float(y.norm())))
  torch.testing.assert_close(x,y,rtol=5e-4,atol=2e-5,msg=name)
 check(a['logits'],r['logits'][lo:hi],'row-logits');loss=a['loss'].detach().clone();dist.all_reduce(loss);check(loss,r['loss'],'global-loss')
 phase('distributed_backward_begin '+setting)
 backward_blocks(model);phase('distributed_backward_end_serial_begin '+setting);r['loss'].backward();phase('serial_backward_end '+setting)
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
 checks.append(dict(setting=setting,plan=([dict(encoder='document',core='replicated',decoder='document'),dict(encoder='replicated',core='document',decoder='replicated')][invocation]),lengths=ls,document_ids=b['document_ids'],errors=errors,gradient_norms=norms,communication=model.communication,seconds_including_serial=elapsed,peak_allocated=torch.cuda.max_memory_allocated()))
 if rank==0:print('checked',setting,'pad_grad',norms['pad'],flush=True)
 del a,r,dx,params
(out/f'check-rank{rank}.json').write_text(json.dumps(checks,indent=2));del model,reference,opt,ropt,p
# Independent calibration uses calibration split only, same architecture/kernels.
phase('calibration_begin');probe=initialize();torch.cuda.synchronize();start=time.perf_counter();planning=calibrate(probe,root,out,'eager-local/official-ieee',root/'workloads/hnet/multidoc_settings.json',('calibration_fourdoc_0',));torch.cuda.synchronize();calibration_seconds=time.perf_counter()-start;del probe
assert planning['identity']['configuration']==CONFIG
# Selected Plan: one heldout exact serial comparison
# assignment; always checked here after the mixed paths.
phase('calibration_end');selected=planning['selected'];extra=[]
if True: # Always verify calibrated Plan; initial paths are DRD and RDR.
 model=initialize();reference=initialize();opt=torch.optim.AdamW(model.parameters(),lr=1e-4);ropt=torch.optim.AdamW(reference.parameters(),lr=1e-4)
 b,ls,t,lo,hi=batch('measurement_fourdoc_1');a=execute_blocks(model,t[lo:hi],ls,selected,0);r=reference(t,ls)
 errors=[];check(a['logits'],r['logits'][lo:hi],'auto-logits');loss=a['loss'].detach().clone();dist.all_reduce(loss);check(loss,r['loss'],'auto-loss');backward_blocks(model);r['loss'].backward()
 params=dict(reference.named_parameters())
 for name,p in model.named_parameters():check(p.grad,params[name].grad,name+'-gradient')
 opt.step();ropt.step()
 for name,p in model.named_parameters():check(p,params[name],name+'-AdamW')
 extra=errors;del a,r,model,reference,opt,ropt,params,p
# Same numeric policy for all actual whole-LM block baselines. Tiny short window.
b,ls,t,lo,hi=batch('measurement_fourdoc_1');bench=[]
for label,plan in [('auto',selected),('document',dict(encoder='document',core='document',decoder='document')),('replicated',dict(encoder='replicated',core='replicated',decoder='replicated'))]:
 existing=next((b for b in bench if b['plan']==plan),None)
 if existing is not None:
  bench.append(dict(existing,label=label,reused_measurement=existing['label']));continue
 phase('bench_begin '+label)
 model=initialize();opt=torch.optim.AdamW(model.parameters(),lr=1e-4)
 def step(j):
  opt.zero_grad(set_to_none=True);a=execute_blocks(model,t[lo:hi],ls,plan,j);backward_blocks(model);opt.step();return a
 a=step(0);windows=[];torch.cuda.reset_peak_memory_stats()
 for j in range(3):
  dist.barrier();torch.cuda.synchronize();start=time.perf_counter();a=step(j+1);torch.cuda.synchronize();ms=torch.tensor((time.perf_counter()-start)*1000,device='cuda');dist.all_reduce(ms,op=dist.ReduceOp.MAX);windows.append(float(ms))
 bench.append(dict(label=label,plan=plan,windows_ms=windows,peak_allocated=torch.cuda.max_memory_allocated(),communication=model.communication))
 del a,model,opt
result=dict(status='PASS',configuration=CONFIG,world=world,checks=checks,selected_extra_check=extra,planning=planning,calibration_seconds=calibration_seconds,bench=bench,snapshot=str(root),
           scope='Random fixed128/192 m1/T6/m1 research LM, no published checkpoint; fixed source-order4 complete document packs, total<=16384 AND max_doc<=4096, not formal Evaluation')
(out/f'rank{rank}.json').write_text(json.dumps(result,indent=2))
if rank==0:print('PASS',out,flush=True)
dist.destroy_process_group()
