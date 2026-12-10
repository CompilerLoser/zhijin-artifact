"""CSA replicated normalized source: local projection, true Feature pool/bank."""
from types import SimpleNamespace
import torch
import torch.distributed as dist
from models.dsk_compress import metadata
from cfp.runtime.transport import owner
from cfp.runtime.dsk_projected import pool,rotate_slice,bank_forward,bank_backward,feature_legal
IDENTITY='dsk-csa4-replicated-source-local-projection-bank-v1'
def forward(adapter,source,lengths,strategy):
 assert source.dtype==torch.float32 and len(source)==sum(lengths)
 world=dist.get_world_size();rank=dist.get_rank();dim=adapter.dim
 pos,ends,ids,mask=metadata(lengths,source.device);ids=torch.where(mask,ids,ends[:,None,None]);allrows=torch.arange(len(ends),device=source.device)
 x=source.detach().requires_grad_(True)
 if strategy=='feature':
  assert feature_legal(adapter.layer.c,dim,world)
  d=dim//world;cols=torch.arange(rank*d,(rank+1)*d,device=x.device)
  weightcols=torch.cat((cols,cols+dim))
  values=torch.cat((x@adapter.kv[:,weightcols],x@adapter.gate[:,weightcols]),1)
  rows=allrows;u=pool(adapter,values,ids,mask,cols)
  stat=u.square().sum(-1,keepdim=True);total=stat.detach().clone();dist.all_reduce(total);total.requires_grad_(True)
  output=rotate_slice(adapter,u*torch.rsqrt(total/dim+adapter.layer.c['norm_eps'])*adapter.norm[cols],pos[ends],cols)
  projected_rows=len(x)
 else:
  assert strategy in ('flat','grouped')
  assignment=owner(ends,len(x),world) if strategy=='grouped' else owner(allrows,len(ends),world)
  rows=allrows[assignment==rank];needed,inverse=torch.unique(ids[rows],sorted=True,return_inverse=True);inverse=inverse.reshape(-1,2,4)
  local=x[needed];values=torch.cat((local@adapter.kv,local@adapter.gate),1);cols=torch.arange(dim,device=x.device)
  u=pool(adapter,values,inverse,mask[rows],cols);output=adapter.finish(u,pos[ends[rows]]);stat=total=None;projected_rows=len(needed)
 flat=bank_forward(output,rows,len(ends),dim,strategy,None)
 return SimpleNamespace(source=x,output=output,flat=flat,row_ids=rows,ends=ends,strategy=strategy,total=total,stat=stat,
  communication=dict(recipe=IDENTITY,strategy=strategy,source_protocol='already replicated source; local read/projection, no source payload collective',projected_rows=projected_rows,projection_columns=4*len(cols),pool_rows=len(rows),pool_columns=len(cols),bank='feature all-gather / reduce-scatter' if strategy=='feature' else 'row all-gather / full-bank SUM then select',RMS_SUM_calls=2 if strategy=='feature' else 0))
def backward(r):
 gradient=r.flat.grad if r.flat.grad is not None else torch.zeros_like(r.flat)
 dy=bank_backward(gradient,r.row_ids,r.strategy,None)
 r.output.backward(dy,retain_graph=r.strategy=='feature')
 if r.strategy=='feature':
  g=r.total.grad.clone();dist.all_reduce(g);r.stat.backward(g)
 return r.source.grad
