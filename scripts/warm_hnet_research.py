"""Single GPU, no process group/collectives: phase-observed same research math."""
import os,json,time
from pathlib import Path
import torch
from models.hnet_research import ResearchByteHNet,CONFIG
from workloads.hnet.load import load_setting

def run():
 torch.cuda.set_device(0);torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False
 assert not torch.distributed.is_initialized()
 root=Path(os.environ['CFP_HNET_SNAPSHOT']);out=Path('/opt/cfp-workspace/src/cfp_next/experment/runs')/('hnet-research-warm-'+os.environ['SLURM_JOB_ID']);out.mkdir(exist_ok=True)
 start=time.perf_counter();events=[];current={};batch=[-1]
 def event(phase,edge):
  torch.cuda.synchronize();now=time.perf_counter();key=(batch[0],phase);r=dict(batch=batch[0],phase=phase,event=edge,elapsed_seconds=now-start)
  if edge=='begin':current[key]=now
  else:r['seconds']=now-current.pop(key,now)
  events.append(r);print(json.dumps(r),flush=True)
  with (out/'events.jsonl').open('a') as f:f.write(json.dumps(r)+'\n')
 torch.manual_seed(52);model=ResearchByteHNet().cuda()
 # Hooks only observe boundaries; no changed tensors, detaches or numerical code.
 handles=[]
 for name in ['encoder','core','decoder']:
  module=getattr(model,name)
  handles.append(module.register_forward_pre_hook(lambda m,a,n=name:event(n+'.forward','begin')))
  handles.append(module.register_forward_hook(lambda m,a,o,n=name:event(n+'.forward','end')))
  handles.append(module.register_full_backward_pre_hook(lambda m,g,n=name:event(n+'.backward','begin')))
  handles.append(module.register_full_backward_hook(lambda m,gi,go,n=name:event(n+'.backward','end')))
 results=[]
 for i,setting in enumerate(['measurement_2048','measurement_4096']):
  batch[0]=i;b=load_setting(root/'workloads/hnet/settings.json',setting);lengths=b['lengths'].tolist();tokens=torch.tensor(b['tokens'].astype('int64'),device='cuda')
  model.zero_grad(set_to_none=True);torch.cuda.reset_peak_memory_stats()
  event('forward','begin');r=model(tokens,lengths);event('forward','end')
  assert torch.isfinite(r['logits']).all() and torch.isfinite(r['loss'])
  event('backward','begin');r['loss'].backward();event('backward','end')
  assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
  grad=dict(pad=model.core.latent.pad_dimension.grad.norm().item(),layers=[sum(p.grad.square().sum().item() for p in layer.parameters())**.5 for layer in model.core.latent.layers])
  assert grad['pad']>0 and all(v>0 for v in grad['layers'])
  results.append(dict(setting=setting,lengths=lengths,document_ids=b['document_ids'],loss=r['loss'].item(),selected_counts=r['core']['selected_counts'],gradient_norms=grad,peak_allocated_bytes=torch.cuda.max_memory_allocated()))
  (out/'progress.json').write_text(json.dumps(results,indent=2));print('finite_complete',setting,grad,flush=True)
  del r
 assert not torch.distributed.is_initialized()
 result=dict(status='PASS',configuration=CONFIG,results=results,events=events,snapshot=str(root),cache=os.environ['CFP_HNET_TRITON_CACHE'],scope='Single-device same model serial forward/loss/backward; no updates or collectives. Synchronized phase durations include any first-use compilation and autotuning, not isolated kernel runtime.')
 (out/'result.json').write_text(json.dumps(result,indent=2));print('PASS',out,flush=True)
if __name__=='__main__':run()
