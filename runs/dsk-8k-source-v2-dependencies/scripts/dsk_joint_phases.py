"""Only CSA projected joint profiling: nested synchronized host intervals."""
import time
from contextlib import contextmanager
import torch
import models.dsk_row as row_model
from cfp.runtime import dsk_projected as row
from cfp.runtime import dsk_projected_replicated as replica
class Phases:
 def __init__(self,query):
  self.query=query;self.stack=[];self.exclusive={};self.inclusive={};self.patch=[];self.loads=[]
 @contextmanager
 def phase(self,name):
  torch.cuda.synchronize();frame=[name,time.perf_counter(),0.];self.stack.append(frame)
  try:yield
  finally:
   torch.cuda.synchronize();elapsed=(time.perf_counter()-frame[1])*1000
   assert self.stack.pop() is frame
   own=elapsed-frame[2];assert own>=-1e-7,(name,own)
   self.exclusive[name]=self.exclusive.get(name,0.)+own
   self.inclusive[name]=self.inclusive.get(name,0.)+elapsed
   if self.stack:self.stack[-1][2]+=elapsed
 def set(self,obj,name,fn):
  self.patch.append((obj,name,getattr(obj,name)));setattr(obj,name,fn)
 def __enter__(self):
  for runtime in (row,replica):
   original=runtime.forward
   def forward(adapter,*a,_fn=original,**kw):
    chain='attention' if adapter.dim==adapter.layer.c['head_dim'] else 'indexer'
    with self.phase('compression:'+chain):r=_fn(adapter,*a,**kw)
    r.profile_chain=chain;self.loads.append(dict(chain=chain,communication=r.communication));return r
   self.set(runtime,'forward',forward)
   original=runtime.backward
   def backward(r,_fn=original):
    with self.phase('compression:'+r.profile_chain):return _fn(r)
   self.set(runtime,'backward',backward)
   for method in ['bank_forward','bank_backward']:
    original=getattr(runtime,method)
    def bank(*a,_fn=original,**kw):
     chain=next(f[0].split(':')[1] for f in reversed(self.stack) if f[0].startswith('compression:'))
     with self.phase('bank:'+chain):return _fn(*a,**kw)
    self.set(runtime,method,bank)
  original=row_model.fetch
  def fetch(*a,**kw):
   if self.query!='replicated':return original(*a,**kw)
   with self.phase('entry'):v,r=original(*a,**kw)
   r.profile_entry=True;return v,r
  self.set(row_model,'fetch',fetch)
  reverse=row_model.fetch_backward
  def fetchback(g,r,*a,**kw):
   if not getattr(r,'profile_entry',False):return reverse(g,r,*a,**kw)
   with self.phase('entry'):return reverse(g,r,*a,**kw)
  self.set(row_model,'fetch_backward',fetchback)
  reduce=row_model.reduce_gradients
  def bucket(*a,**kw):
   with self.phase('bucket'):return reduce(*a,**kw)
  self.set(row_model,'reduce_gradients',bucket)
  return self
 def __exit__(self,*args):
  for obj,name,old in reversed(self.patch):setattr(obj,name,old)
