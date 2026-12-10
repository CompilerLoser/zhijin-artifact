"""Fixed PP2 stage primitives; two SPMD ranks per stage, explicit invocation records."""
from dataclasses import dataclass
import torch
import torch.distributed as dist
from torch.nn import functional as F
from cfp.runtime.transport import fetch
from models.dsk_row import reduce_gradients

@dataclass
class Invocation:
 identity: tuple
 lengths: list
 x: object
 y: object
 kl: object
 core_record: object
 communication: dict
 embedded: object
 objective: object
 logits: object
 routes: tuple
 group: object
 plan: object

def stage_forward(model,stage,tokens,lengths,plan,group,identity,total_tokens,total_targets,activation=None):
 core=model.layers[0];core.gradient_mode='none'
 embedded=model.embed(tokens) if stage==0 else None
 x=(embedded if stage==0 else activation).detach().requires_grad_(True)
 y,kl=core.execute(x,tokens,lengths,plan,group=group)
 if model.ratios[stage]==128 and getattr(core,'audit_routes',False):
  assert not kl.any() and not any('indexer' in name for name in core.p)
 core.communication['ratio']=model.ratios[stage]
 core.communication['SPMD_group_ranks']=dist.get_process_group_ranks(group)
 objective=kl.sum()/total_tokens;logits=None
 if stage==1:
  n=sum(lengths);r=dist.get_rank(group);w=dist.get_world_size(group);lo=r*((n+w-1)//w)
  ids=torch.arange(lo,lo+len(tokens),device=tokens.device);ends=torch.tensor(lengths,device=tokens.device).cumsum(0)-1
  valid=~torch.isin(ids,ends);labels,lr=fetch(tokens[:,None].float(),ids[valid]+1,n,group=group)
  logits=model.logits(y);objective=objective+F.cross_entropy(logits[valid],labels[:,0].long(),reduction='sum')/total_targets
  core.communication['label_halo_rows']=sum(lr.send_counts)
 record=Invocation(identity,list(lengths),x,y,kl,core.row_record,core.communication,embedded,objective,logits,
  (((core.audit_compressed_ids if model.ratios[stage]==128 else core.topk_ids).detach().clone(),core.route_ids.detach().clone()) if getattr(core,'audit_routes',False) else None),group,plan)
 core.row_record=None
 return record

def stage_backward(model,record,gradient=None):
 core=model.layers[0];assert core.row_record is None
 core.row_record=record.core_record;core.communication=record.communication;core.process_group=record.group
 core.bind_lengths(record.lengths);core.layer_plan=record.plan
 loss=record.objective if gradient is None else record.objective+(record.y*gradient).sum()
 core.execute_backward(loss)
 if record.embedded is not None:record.embedded.backward(record.x.grad)
 record.core_record=None
 return record.x.grad

def finish_stage(model,group):
 reduce_gradients(model.parameters(),'bucket',group=group)
 return dict(parameter_SUM_calls=1,payload_bytes=sum(p.numel()*4 for p in model.parameters()),group_ranks=dist.get_process_group_ranks(group))

def send_forward(record,tokens,peer,pair,total_tokens,total_targets):
 lengths=record.lengths
 header=torch.tensor([*record.identity,sum(lengths),len(lengths),len(tokens),record.y.shape[1],record.y.shape[2],total_tokens,total_targets],device='cuda',dtype=torch.int64)
 payload=[header,torch.tensor(lengths,device='cuda',dtype=torch.int64),tokens.contiguous(),record.y.detach().contiguous()]
 works=[dist.isend(v,dst=peer,group=pair) for v in payload]
 return works,payload

def receive_forward(identity,peer,pair):
 header=torch.empty(9,device='cuda',dtype=torch.int64);dist.recv(header,src=peer,group=pair)
 step,micro,n,ndocs,rows,hc,width,total_tokens,total_targets=header.tolist()
 assert (step,micro)==identity
 lengths=torch.empty(ndocs,device='cuda',dtype=torch.int64);dist.recv(lengths,src=peer,group=pair)
 tokens=torch.empty(rows,device='cuda',dtype=torch.int64);dist.recv(tokens,src=peer,group=pair)
 activation=torch.empty((rows,hc,width),device='cuda');dist.recv(activation,src=peer,group=pair)
 ls=lengths.tolist();assert sum(ls)==n
 return tokens,ls,activation,total_tokens,total_targets

def send_backward(identity,gradient,peer,pair):
 header=torch.tensor([*identity,*gradient.shape],device='cuda',dtype=torch.int64)
 payload=[header,gradient.detach().contiguous()]
 return [dist.isend(v,dst=peer,group=pair) for v in payload],payload

def receive_backward(record,peer,pair):
 header=torch.empty(5,device='cuda',dtype=torch.int64);dist.recv(header,src=peer,group=pair)
 assert header.tolist()==[*record.identity,*record.y.shape]
 gradient=torch.empty_like(record.y);dist.recv(gradient,src=peer,group=pair);return gradient
def complete(packet):
 for work in packet[0]:work.wait()

