"""Finite scalar-ABI classes for current FP32 width128 chunk64 official EMA.
No promise of coverage for other dtype/width/layout/pointer classes.
"""
import sys,time
import torch
from models.hnet_scan import official_ema,load_vendor

def ema_class_representatives(max_length=16384):
 def category(v):return 'one' if v==1 else 'div16' if v%16==0 else 'other'
 representatives={}
 for n in range(1,max_length+1):
  c=(n+63)//64
  # Observed scalar ABI: L,C,2C plus strides128L,128C,64C,4096C
  # (latter products always div16). 2C is ddA scratch stride: dim128/64.
  key=tuple(category(v) for v in (n,c,2*c))
  representatives.setdefault(key,n)
 return [dict(length=n,classes=list(key)) for key,n in representatives.items()]

def warm_ema_classes(emit,max_length=16384):
 load_vendor()
 from mamba_ssm.ops.triton import ssd_combined
 from triton.runtime.jit import JITFunction
 targets={'_state_passing_fwd_kernel','_state_passing_bwd_kernel','_chunk_scan_bwd_dstates_kernel'};hooks=[];seen=set();current=[None]
 for module_name,module in list(sys.modules.items()):
  if not module_name.startswith('mamba_ssm.ops.triton'):continue
  for obj in list(vars(module).values()):
   visited=set()
   while hasattr(obj,'fn') and not isinstance(obj,JITFunction) and id(obj) not in visited:visited.add(id(obj));obj=obj.fn
   if not isinstance(obj,JITFunction) or obj.__name__ not in targets or id(obj) in seen:continue
   seen.add(id(obj));captured=set()
   def hook(*args,_fn=obj,_captured=captured,**kwargs):
    if current[0] in _captured:return
    _captured.add(current[0]);device=torch.cuda.current_device()
    _,_,_,backend,binder=_fn.device_caches[device];bound,specialization,options=binder(*args,**kwargs)
    _,signature,constants,attrs=_fn._pack_args(backend,kwargs,bound,specialization,options)
    def mapped(d):return { _fn.arg_names[k[0]]:v for k,v in d.items() }
    emit('warm_abi',length=current[0],kernel=_fn.__name__,signature=signature,constants=mapped(constants),attrs=mapped(attrs),actual_scalars={k:v for k,v in bound.items() if isinstance(v,(int,bool,float)) or v is None})
   obj.add_pre_run_hook(hook);hooks.append((obj,hook))
 reps=ema_class_representatives(max_length);results=[]
 try:
  # Normal length FIRST chooses ordinary autotune configs. No training parameters.
  for n in [1007]+[r['length'] for r in reps]:
   current[0]=n;emit('warm_begin',length=n);torch.manual_seed(123)
   v=torch.randn(n,128,device='cuda',requires_grad=True);p=torch.full((n,),.4,device='cuda',requires_grad=True)
   torch.cuda.synchronize();s=time.perf_counter();y=official_ema(v,p,[n]);y.square().mean().backward();torch.cuda.synchronize()
   assert torch.isfinite(v.grad).all() and torch.isfinite(p.grad).all()
   results.append(dict(length=n,seconds=time.perf_counter()-s));emit('warm_end',**results[-1]);del v,p,y
 finally:
  for fn,hook in hooks:fn.pre_run_hooks.remove(hook)
 return dict(representatives=reps,results=results,scope='Scalar ABI candidate coverage, verified binder attrs for3kernels; no universal kernel/pointer/layout completeness claim')
