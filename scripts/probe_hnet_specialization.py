"""Observed-length EMA compilation-key probe; no vendor or JIT-policy changes."""
import os,json,time,sys
from pathlib import Path
import torch
from triton import knobs
from triton.runtime.jit import JITFunction
from models.hnet_scan import load_vendor,official_ema
rank=0;torch.cuda.set_device(0);torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False
out=Path('/opt/cfp-workspace/src/cfp_next/experment/runs')/('hnet-specialization-'+os.environ['SLURM_JOB_ID']);out.mkdir(exist_ok=True)
log=(out/'keys.jsonl').open('w',buffering=1);state={'length':None,'phase':'import'};latest={};seen=set();start=time.perf_counter()
def simple(x):
 if isinstance(x,torch.Tensor):return dict(dtype=str(x.dtype),shape=list(x.shape),stride=list(x.stride()),pointer_mod16=x.data_ptr()%16)
 if x is None or isinstance(x,(bool,int,float,str)):return x
 return str(x)
def emit(kind,**kw):log.write(json.dumps(dict(kind=kind,**state,elapsed_seconds=time.perf_counter()-start,**kw),default=str)+'\n')
old=knobs.compilation.listener
def listener(**kw):
 src=kw['src'];fn=src.fn;t=kw['times'];names=fn.arg_names
 def entries(d):return [dict(index=list(k),name=names[k[0]],value=simple(v)) for k,v in d.items()]
 emit('compile',kernel=src.name,source_hash=src.hash(),signature=src.signature,constants=entries(src.constants),attrs=entries(src.attrs),arg_names=names,do_not_specialize=fn.do_not_specialize,do_not_specialize_on_alignment=fn.do_not_specialize_on_alignment,actual_arguments=latest.get(src.name),cache_hit=kw['cache_hit'],seconds=(t.ir_initialization+t.store_results+sum(v for _,v in t.lowering_stages))/1e6,stages_us=list(t.lowering_stages),options={k:kw['metadata'].get(k) for k in ['num_warps','num_stages','num_ctas','TRITON_F32_DEFAULT']})
 if old is not None:old(**kw)
knobs.compilation.listener=listener
load_vendor()
from mamba_ssm.ops.triton import ssd_combined
functions={}
for module_name,module in list(sys.modules.items()):
 if not module_name.startswith('mamba_ssm.ops.triton'):continue
 for obj in list(vars(module).values()):
  visited=set()
  while hasattr(obj,'fn') and not isinstance(obj,JITFunction) and id(obj) not in visited:
   visited.add(id(obj));obj=obj.fn
  if isinstance(obj,JITFunction):functions[id(obj)]=obj
for fn in functions.values():
 def hook(*args,_fn=fn,**kwargs):
  bound=dict(zip(_fn.arg_names,args));bound.update({k:v for k,v in kwargs.items() if k in _fn.arg_names});meta={k:simple(v) for k,v in bound.items()};latest[_fn.__name__]=meta
  key=(state['length'],state['phase'],_fn.__name__,json.dumps(meta,sort_keys=True))
  if key not in seen:seen.add(key);emit('binding',kernel=_fn.__name__,actual_arguments=meta)
 fn.add_pre_run_hook(hook)
results=[]
for n in [1007,1008,1009,1512,1513]:
 state.update(length=n,phase='forward');torch.manual_seed(52);v=torch.randn(n,128,device='cuda',requires_grad=True);p=torch.full((n,),.4,device='cuda',requires_grad=True)
 torch.cuda.synchronize();s=time.perf_counter();emit('begin');y=official_ema(v,p,[n]);torch.cuda.synchronize();fw=time.perf_counter()-s;emit('end',seconds=fw)
 state['phase']='backward';s=time.perf_counter();emit('begin');y.square().mean().backward();torch.cuda.synchronize();bw=time.perf_counter()-s;emit('end',seconds=bw)
 assert torch.isfinite(v.grad).all() and torch.isfinite(p.grad).all()
 results.append(dict(length=n,forward_seconds=fw,backward_seconds=bw));print(json.dumps(results[-1]),flush=True);(out/'progress.json').write_text(json.dumps(results,indent=2));del v,p,y
log.close();(out/'result.json').write_text(json.dumps(dict(status='PASS',results=results,scope='Synthetic observed-length compilation-key probe only; official EMA width128,chunk64,FP32 IEEE,seq_idx. No LM/oracle/optimizer or policy changes.'),indent=2));print('PASS',out,flush=True)
