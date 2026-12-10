"""Projected CSA/r4 compression; actual row-owner projection common to all strategies."""
from types import SimpleNamespace
import torch
import torch.distributed as dist
from models.dsk_compress import metadata
from cfp.runtime.transport import owner,fetch,fetch_backward,gather_output,gather_backward
IDENTITY='dsk-csa4-rowowner-projection-feature-bank-v1'
def feature_legal(c,dim,world):
 if dim%world or c['rope_dim']>dim or c['rope_dim']%2:return False
 start=dim-c['rope_dim'];d=dim//world
 return all((max(r*d,start)-start)%2==0 and (min((r+1)*d,dim)-start)%2==0 for r in range(world) if (r+1)*d>start)
def exchange(x,send,recv,group):
 y=x.new_empty((sum(recv),x.shape[1]));dist.all_to_all_single(y,x.contiguous(),recv,send,group=group);return y
def pool(adapter,values,inverse,mask,cols):
 d=len(cols);projected=values[:,:2*d].reshape(-1,2,d);gates=values[:,2*d:].reshape(-1,2,d)
 branch=torch.arange(2,device=values.device)[None,:,None]
 v=projected[inverse,branch];z=gates[inverse,branch]+adapter.bias[:,:,cols].permute(1,0,2)[None]
 probability=z.masked_fill(~mask[:,:,:,None],-torch.inf).flatten(1,2).softmax(1).reshape_as(z)
 return (probability*v).sum((1,2))
def rotate_slice(adapter,value,position,cols):
 c=adapter.layer.c;start=adapter.dim-c['rope_dim'];plain=int((cols<start).sum())
 if plain==len(cols):return value
 pairs=value[:,plain:].reshape(len(value),-1,2);a,b=pairs.unbind(-1)
 frequencies=adapter.layer.frequency[((cols[plain:][::2]-start)//2).long()]
 angle=(position-3)[:,None]*frequencies
 rot=torch.stack((a*angle.cos()-b*angle.sin(),a*angle.sin()+b*angle.cos()),-1).flatten(1)
 return torch.cat((value[:,:plain],rot),1)
def bank_forward(output,rows,count,dim,strategy,group):
 world=dist.get_world_size(group)
 if strategy=='feature':
  packed=output.new_empty((world*count,dim//world));dist.all_gather_into_tensor(packed,output.contiguous(),group=group)
  value=torch.cat(packed.chunk(world,0),1)
 else:value=gather_output(output,rows,count,group=group)
 return value.detach().requires_grad_(True)
def bank_backward(gradient,rows,strategy,group):
 if strategy!='feature':return gather_backward(gradient,rows,group=group)
 world=dist.get_world_size(group);packed=torch.cat(gradient.chunk(world,1),0).contiguous()
 local=gradient.new_empty((len(gradient),gradient.shape[1]//world));dist.reduce_scatter_tensor(local,packed,group=group)
 return local

def forward(adapter,source,lengths,strategy,group=None,relation=None,bank_policy="legacy"):
 assert source.dtype==torch.float32
 assert bank_policy in ('legacy','ordered')
 rank=dist.get_rank(group);world=dist.get_world_size(group);dim=adapter.dim;n=sum(lengths)
 pos,ends,ids,mask=metadata(lengths,source.device) if relation is None else relation
 ids=torch.where(mask,ids,ends[:,None,None]);allrows=torch.arange(len(ends),device=source.device)
 x=source.detach().requires_grad_(True)
 projected=torch.cat((x@adapter.kv,x@adapter.gate),1)
 record=SimpleNamespace(strategy=strategy,group=group,source=x,projected=projected,dim=dim,ends=ends)
 if strategy=='feature':
  assert feature_legal(adapter.layer.c,dim,world),'Feature shard cuts a RoPE pair or cannot divide dimension'
  d=dim//world;cols=torch.arange(rank*d,(rank+1)*d,device=source.device)
  packed=torch.cat([projected.detach().reshape(-1,4,dim)[:,:,r*d:(r+1)*d].reshape(-1,4*d) for r in range(world)],0)
  counts=torch.full((world,),len(source),device=source.device,dtype=torch.int64);received=torch.empty_like(counts);dist.all_to_all_single(received,counts,group=group)
  send=counts.tolist();recv=received.tolist()
  values=exchange(packed,send,recv,group).detach().requires_grad_(True)
  u=pool(adapter,values,ids,mask,cols);stat=u.square().sum(-1,keepdim=True)
  total=stat.detach().clone();dist.all_reduce(total,group=group);total.requires_grad_(True)
  normalized=u*torch.rsqrt(total/dim+adapter.layer.c['norm_eps'])*adapter.norm[cols]
  output=rotate_slice(adapter,normalized,pos[ends],cols)
  record.send=send;record.recv=recv;record.stat=stat;record.total=total;rows=allrows
 else:
  assert strategy in ('flat','grouped')
  assignment=owner(ends,n,world) if strategy=='grouped' else owner(allrows,len(ends),world)
  rows=allrows[assignment==rank];needed,inverse=torch.unique(ids[rows],sorted=True,return_inverse=True)
  inverse=inverse.reshape(-1,2,4)
  values,transfer=fetch(projected.detach(),needed,n,group=group)
  u=pool(adapter,values,inverse,mask[rows],torch.arange(dim,device=source.device))
  output=adapter.finish(u,pos[ends[rows]]);record.transfer=transfer
 record.row_ids=rows;record.values=values;record.output=output
 if bank_policy=='ordered' and strategy!='feature':
  from cfp.runtime.dsk_ordered_bank import forward as ordered_forward
  record.flat,record.ordered_bank=ordered_forward(output,rows,ends,n,strategy,group)
 else:record.flat=bank_forward(output,rows,len(ends),dim,strategy,group)
 record.communication=dict(recipe=IDENTITY,strategy=strategy,source_rows=len(source),projection_columns=4*dim,local_pool_columns=dim//world if strategy=='feature' else dim,
  local_pool_rows=len(rows),valid_KV=len(ends),bank='feature all-gather / reduce-scatter' if strategy=='feature' else 'row all-gather / full-bank SUM then select',
  source_protocol='row->feature all-to-all + inverse' if strategy=='feature' else 'deduplicated counts/IDs/projected rows + scatter-add inverse',
  feature_norm_scalar_elements=len(ends) if strategy=='feature' else 0,feature_norm_collectives=2 if strategy=='feature' else 0,
  projection_and_parameter_policy='one row-owner kv/gate projection per chain, replicated parameters, caller performs final SUM',
  source_counts=record.send if strategy=='feature' else record.transfer.send_counts)
 if hasattr(record,'ordered_bank'):
  record.communication['recipe']=IDENTITY+'+'+record.ordered_bank.communication['recipe']
  record.communication['bank']=record.ordered_bank.communication
 return record
def backward(record):
 r=record;gradient=r.flat.grad if r.flat.grad is not None else torch.zeros_like(r.flat)
 if hasattr(r,'ordered_bank'):
  from cfp.runtime.dsk_ordered_bank import backward as ordered_backward
  dy=ordered_backward(gradient,r.ordered_bank)
 else:dy=bank_backward(gradient,r.row_ids,r.strategy,r.group)
 r.output.backward(dy,retain_graph=r.strategy=='feature')
 if r.strategy=='feature':
  gradstat=r.total.grad.clone();dist.all_reduce(gradstat,group=r.group);r.stat.backward(gradstat)
  returned=exchange(r.values.grad,r.recv,r.send,r.group)
  d=r.dim//dist.get_world_size(r.group);local=len(r.source)
  gradprojected=torch.cat([part.reshape(local,4,d) for part in returned.split(local)],2).reshape(local,4*r.dim)
 else:gradprojected=fetch_backward(r.values.grad,r.transfer)
 r.projected.backward(gradprojected)
 return r.source.grad

