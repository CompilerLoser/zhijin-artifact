"""Official HCA128 single-window projected recipe; no overlap or Indexer."""
from types import SimpleNamespace
import torch
import torch.distributed as dist
from cfp.runtime.transport import owner,fetch,fetch_backward
from cfp.runtime.dsk_projected import exchange,bank_forward,bank_backward,feature_legal
IDENTITY='dsk-hca128-rowowner-projection-feature-bank-v1'
def metadata(lengths,device):
 lens=torch.tensor(lengths,device=device);origins=torch.repeat_interleave(lens.cumsum(0)-lens,lens)
 pos=torch.arange(sum(lengths),device=device)-origins;ends=torch.where((pos+1)%128==0)[0]
 ids=ends[:,None]-127+torch.arange(128,device=device)[None]
 return pos,ends,ids
def finish_slice(layer,u,total,position,cols):
 c=layer.c;dim=c['head_dim'];prefix='attention__compress__'
 y=u*torch.rsqrt(total/dim+c['norm_eps'])*layer.p[prefix+'norm'][cols]
 start=dim-c['rope_dim'];plain=int((cols<start).sum())
 if plain==len(cols):return y
 pairs=y[:,plain:].reshape(len(y),-1,2);a,b=pairs.unbind(-1)
 frequencies=layer.frequency[((cols[plain:][::2]-start)//2).long()]
 angle=position[:,None]*frequencies
 rot=torch.stack((a*angle.cos()-b*angle.sin(),a*angle.sin()+b*angle.cos()),-1).flatten(1)
 return torch.cat((y[:,:plain],rot),1)
def forward(layer,source,lengths,strategy,group=None,relation=None,bank_policy="legacy"):
 assert bank_policy in ('legacy','ordered')
 rank=dist.get_rank(group);world=dist.get_world_size(group);d=layer.c['head_dim'];n=sum(lengths);p=layer.p;prefix='attention__compress__'
 pos,ends,ids=metadata(lengths,source.device) if relation is None else relation
 x=source.detach().requires_grad_(True);r=SimpleNamespace(strategy=strategy,group=group,source=x,ends=ends,dim=d,empty=len(ends)==0)
 if r.empty:
  r.flat=x.new_empty((0,d),requires_grad=True)
  r.communication=dict(ratio=128,strategy=strategy,valid_KV=0,recipe=IDENTITY,empty='globally empty bank; all ranks skip compression payload/norm collectives')
  return r
 projected=torch.cat((x@p[prefix+'kv'],x@p[prefix+'gate']),1);r.projected=projected;allrows=torch.arange(len(ends),device=x.device)
 if strategy=='feature':
  assert feature_legal(layer.c,d,world)
  width=d//world;cols=torch.arange(rank*width,(rank+1)*width,device=x.device)
  packed=torch.cat([projected.detach().reshape(-1,2,d)[:,:,i*width:(i+1)*width].reshape(-1,2*width) for i in range(world)],0)
  cnt=torch.full((world,),len(x),device=x.device,dtype=torch.int64);rcnt=torch.empty_like(cnt);dist.all_to_all_single(rcnt,cnt,group=group)
  r.send=cnt.tolist();r.recv=rcnt.tolist();values=exchange(packed,r.send,r.recv,group).detach().requires_grad_(True)
  inverse=ids;rows=allrows
 else:
  assert strategy in ('flat','grouped')
  assignment=owner(ends,n,world) if strategy=='grouped' else owner(allrows,len(ends),world);rows=allrows[assignment==rank]
  needed,inverse=torch.unique(ids[rows],sorted=True,return_inverse=True);inverse=inverse.reshape(-1,128)
  values,r.transfer=fetch(projected.detach(),needed,n,group=group);cols=torch.arange(d,device=x.device);width=d
 value,gate=values.split(width,dim=1)
 u=(value[inverse]*(gate[inverse]+p[prefix+'bias'][:,cols][None]).softmax(1)).sum(1)
 if strategy=='feature':
  stat=u.square().sum(-1,keepdim=True);total=stat.detach().clone();dist.all_reduce(total,group=group);total.requires_grad_(True)
  output=finish_slice(layer,u,total,pos[ends]-127,cols);r.stat=stat;r.total=total
 else:output=layer.rotary(layer.rms(u,p[prefix+'norm']),pos[ends[rows]]-127)
 r.values=values;r.output=output;r.row_ids=rows;
 if bank_policy=='ordered' and strategy!='feature':
  from cfp.runtime.dsk_ordered_bank import forward as ordered_forward
  r.flat,r.ordered_bank=ordered_forward(output,rows,ends,n,strategy,group)
 else:r.flat=bank_forward(output,rows,len(ends),d,strategy,group)
 r.communication=dict(ratio=128,recipe=IDENTITY,strategy=strategy,source_rows=len(x),projection_columns=2*d,local_pool_columns=width,local_pool_rows=len(rows),valid_KV=len(ends),
  bank='feature all-gather / reduce-scatter' if strategy=='feature' else 'row all-gather / full-bank SUM then select',indexer=False,
  feature_norm_collectives=2 if strategy=='feature' else 0,source_counts=r.send if strategy=='feature' else r.transfer.send_counts)
 if hasattr(r,'ordered_bank'):
  r.communication['recipe']=IDENTITY+'+'+r.ordered_bank.communication['recipe']
  r.communication['bank']=r.ordered_bank.communication
 return r
def backward(r):
 if r.empty:return torch.zeros_like(r.source)
 grad=r.flat.grad if r.flat.grad is not None else torch.zeros_like(r.flat)
 if hasattr(r,'ordered_bank'):
  from cfp.runtime.dsk_ordered_bank import backward as ordered_backward
  dy=ordered_backward(grad,r.ordered_bank)
 else:dy=bank_backward(grad,r.row_ids,r.strategy,r.group)
 r.output.backward(dy,retain_graph=r.strategy=='feature')
 if r.strategy=='feature':
  gs=r.total.grad.clone();dist.all_reduce(gs,group=r.group);r.stat.backward(gs)
  returned=exchange(r.values.grad,r.recv,r.send,r.group);width=r.dim//dist.get_world_size(r.group);local=len(r.source)
  gp=torch.cat([part.reshape(local,2,width) for part in returned.split(local)],2).reshape(local,2*r.dim)
 else:gp=fetch_backward(r.values.grad,r.transfer)
 r.projected.backward(gp);return r.source.grad

