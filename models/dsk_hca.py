"""Reduced official HCA128 decoder; original mHC/window/query/MoE and full causal KV."""
import torch
import numpy as np
from models.dsk_layer import ReferenceLayer
from models.dsk_row import RowLayer,reduce_gradients,transfer_stats
from cfp.runtime.transport import fetch,fetch_backward
from cfp.runtime import dsk_projected_hca as runtime
from deepseek_layer_spec import initialized_parameters

class HCAReference(ReferenceLayer):
 def __init__(self,c,lengths,program='O',device=None):
  super().__init__(c,[max(4,int(n)) for n in lengths],program,device)
  self.bind_lengths(lengths);self.c['compress_ratio']=128
  for name in list(self.p):
   if name.startswith('attention__indexer__'):del self.p[name]
  w,d=self.c['width'],self.c['head_dim'];prefix='attention__compress__'
  for key,shape in [('kv',(w,d)),('gate',(w,d)),('bias',(128,d)),('norm',(d,))]:
   self.p[prefix+key]=torch.nn.Parameter(torch.empty(shape,device=device))
 def initialize(self,seed=314):
  with torch.no_grad():
   for name,value in initialized_parameters(self.c,seed,self.program):
    if name in self.p and not name.startswith('attention__compress__'):self.p[name].copy_(torch.from_numpy(value).to(self.p[name].device))
   with torch.random.fork_rng(devices=[next(self.parameters()).device.index]):
    torch.manual_seed(seed+128)
    for key in ('kv','gate','bias'):self.p['attention__compress__'+key].normal_(0,.01 if key=='bias' else .02)
    self.p['attention__compress__norm'].fill_(1.)
  return self
 def bind_lengths(self,lengths):
  self.lengths=tuple(lengths);self.tokens=sum(lengths)
 def reference_compression(self,x):
  # Independent per-document, per-complete-block implementation of official
  # HCA equations. Does not call distributed metadata/pool/finish.
  p=self.p;c=self.c;prefix='attention__compress__'
  value=x@p[prefix+'kv'];gate=x@p[prefix+'gate'];outputs=[];ends=[];base=0
  for length in self.lengths:
   for start in range(0,length-127,128):
    weights=(gate[base+start:base+start+128]+p[prefix+'bias']).softmax(0)
    u=(weights*value[base+start:base+start+128]).sum(0)
    y=u*torch.rsqrt(u.square().mean()+c['norm_eps'])*p[prefix+'norm']
    pairs=y[-c['rope_dim']:].reshape(-1,2);a,b=pairs.unbind(-1);angle=start*self.frequency
    rotated=torch.stack((a*angle.cos()-b*angle.sin(),a*angle.sin()+b*angle.cos()),-1).flatten()
    outputs.append(torch.cat((y[:-c['rope_dim']],rotated)));ends.append(base+start+127)
   base+=length
  return (torch.stack(outputs) if outputs else x.new_empty((0,c['head_dim']))),torch.tensor(ends,device=x.device,dtype=torch.long)
 def attention_and_tail(self,x,tokens,leaf,post,comb,global_ids,pos,docs,window_values,window_ids,raw_mask,compressed,ends):
  c,p=self.c,self.p;local=len(x)
  latent=self.rms(leaf@p['attention__q_down'],p['attention__q_norm'])
  query=self.rotary(self.rms((latent@p['attention__q_up']).reshape(local,c['heads'],c['head_dim']),1.),pos[global_ids])
  allowed=(global_ids[:,None]>=ends[None])&(docs[global_ids,None]==docs[ends][None])
  compids=torch.arange(len(ends),device=x.device)[None].expand(local,-1)
  indices=torch.cat((window_ids,compids+len(window_values)),1);mask=torch.cat((raw_mask,allowed),1)
  attended,_=self.attention_kernel(query,torch.cat((window_values,compressed)),indices,mask,p['attention__sink'])
  attended=self.rotary(attended,pos[global_ids],inverse=True)
  attended=torch.einsum('t g d,g d r->t g r',attended.reshape(local,c['output_groups'],-1),p['attention__out_a']).reshape(local,-1)@p['attention__out_b']
  residual=self.hc_post(attended,x,post,comb);z,post,comb=self.hc_pre('hc_ffn__',residual)
  output=self.hc_post(self.moe(self.rms(z,p['ffn_norm']),tokens),residual,post,comb)
  if getattr(self,'audit_routes',False):self.audit_compressed_ids=torch.where(allowed,ends[None],-1).detach()
  return output,output.new_zeros(local)
 def forward(self,x,tokens,starts):
  n=len(x);ids=torch.arange(n,device=x.device);origins=torch.where(starts,ids,0)
  pos=ids-torch.cummax(origins,0)[0];docs=starts.long().cumsum(0)-1
  z,post,comb=self.hc_pre('hc_attn__',x);a=self.rms(z,self.p['attn_norm'])
  window=self.rotary(self.rms(a@self.p['attention__window_kv'],self.p['attention__window_norm']),pos)
  offsets=torch.arange(self.c['window'],device=x.device);raw=(ids[:,None]-offsets).clamp(min=0)
  mask=(ids[:,None]>=offsets)&(docs[ids,None]==docs[raw])
  compressed,ends=self.reference_compression(a)
  return self.attention_and_tail(x,tokens,a,post,comb,ids,pos,docs,window,raw,mask,compressed,ends)

class HCARowLayer(RowLayer,HCAReference):
 def execute(self,x,tokens,lengths,plan,group=None):
  assert plan.query=='row' and plan.indexer_compression in ('none','flat'), 'HCA has no Indexer'
  self.bind_lengths(lengths);self.process_group=group;self.layer_plan=plan
  n=sum(lengths);rank=torch.distributed.get_rank(group);world=torch.distributed.get_world_size(group);lo=rank*((n+world-1)//world)
  self.tokens=len(x)
  ids=torch.arange(lo,lo+len(x),device=x.device);relation=runtime.metadata(lengths,x.device);pos,ends,_=relation
  docs=torch.repeat_interleave(torch.arange(len(lengths),device=x.device),torch.tensor(lengths,device=x.device))
  z,post,comb=self.hc_pre('hc_attn__',x);a=self.rms(z,self.p['attn_norm']);leaf=a.detach().requires_grad_(True)
  window=self.rotary(self.rms(leaf@self.p['attention__window_kv'],self.p['attention__window_norm']),pos[ids])
  offsets=torch.arange(self.c['window'],device=x.device);raw=(ids[:,None]-offsets).clamp(min=0)
  mask=(ids[:,None]>=offsets)&(docs[ids,None]==docs[raw]);needed=torch.unique(raw[mask],sorted=True)
  wv,wr=fetch(window.detach(),needed,n,group=group);wi=torch.zeros_like(raw);wi[mask]=torch.searchsorted(needed,raw[mask])
  rec=runtime.forward(self,leaf.detach(),lengths,plan.attention_compression,group,relation)
  y,kl=self.attention_and_tail(x,tokens,leaf,post,comb,ids,pos,docs,wv,wi,mask,rec.flat,ends)
  self.row_record=(a,leaf,window,wv,wr,rec)
  self.communication=dict(ratio=128,query='row',indexer=False,KL=False,window=transfer_stats(wr,self.c['head_dim']),compression=[rec.communication])
  return y,kl
 def execute_backward(self,loss):
  a,leaf,window,wv,wr,rec=self.row_record
  loss.backward(retain_graph=True);dx=runtime.backward(rec)
  window.backward(fetch_backward(wv.grad,wr));a.backward(leaf.grad+dx)
  mode=getattr(self,'gradient_mode','individual');reduce_gradients(self.parameters(),mode,group=self.process_group)
  self.communication['parameter_allreduce_calls']=0 if mode=='none' else 1
  self.row_record=None

