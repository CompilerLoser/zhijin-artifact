"""Document Router/EMA with explicit selected-row six-layer latent middle."""
import torch
import torch.distributed as dist
from cfp.runtime.transport import fetch,fetch_backward,fetch_indexed,indexed_backward
from models.hnet_reference import StraightThroughOne
from models.hnet_latent_sharded import forward as latent_forward,paired_backward as latent_backward,row_ids
from models.hnet_distributed import stats

def forward(core,x,ctx):
 lengths=ctx.doc_lengths
 if lengths:
  probs,mask,chosen=core.route(x,lengths);local_counts=[int(m.sum()) for m in mask.split(lengths)];selected=x[mask]
 else:
  local_counts=[];selected=x;probs=x.new_empty((0,2));mask=torch.zeros(0,device=x.device,dtype=torch.bool)
 counts=torch.zeros(len(ctx.lengths),device=x.device,dtype=torch.long)
 for doc,n in zip(ctx.own_docs,local_counts):counts[doc]=n
 dist.all_reduce(counts) # one owner-supplied per-doc count vector, no repeated count SUM
 counts=counts.tolist();total=sum(counts);owned=[];owners=[];offset=0
 for doc,n in enumerate(counts):
  # Match BlockContext's contiguous document ownership, NOT helper's RR owner.
  owner=ctx.doc_owners[doc]
  owners.extend([owner]*n)
  if owner==ctx.rank:owned.extend(range(offset,offset+n))
  offset+=n
 owned=torch.tensor(owned,device=x.device,dtype=torch.long);owners=torch.tensor(owners,device=x.device,dtype=torch.long)
 rows=row_ids(total,x.device)
 sx,entry=fetch_indexed(selected.detach(),owned,rows,owners)
 ly,latent=latent_forward(core.latent,sx,counts,'row',reuse_mapping=getattr(core,'latent_mapping_reuse',False))
 doc_latent,exit_record=fetch(ly.detach(),owned,total)
 if lengths:
  scanned=core.scan(doc_latent,probs[mask,1],local_counts)
  restored=scanned[mask.long().cumsum(0)-1];residual=core.residual_proj(x.to(core.residual_proj.weight.dtype))
  out=(restored.to(residual.dtype)*StraightThroughOne.apply(chosen)+residual).to(x.dtype);prob=probs[:,1].sum()
 else:out=x*1+doc_latent.sum()*0;prob=x.sum()*0
 f=total/ctx.n;ratio=core.target_ratio;aux=((1-f)/ctx.world+(ratio*f-1)*prob/ctx.n)*ratio/(ratio-1)
 record=dict(probabilities=probs,out=out,aux=aux,selected=selected,doc_latent=doc_latent,entry=entry,exit=exit_record,latent=latent)
 communication=dict(count_vector_elements=len(counts),global_selected_counts=counts,doc_selected_ids=owned.tolist(),row_selected_count=len(rows),entry=stats(entry),exit=stats(exit_record),latent=latent['stats'],latent_protocol_counts=latent['protocol_counts'],owner_policy=ctx.owner_policy,parameter_SUM='outer LM only')
 return out,aux,local_counts,record,communication

def paired_backward(record,dy,da):
 torch.autograd.backward((record['out'],record['aux']),(dy,da))
 row_dy=fetch_backward(record['doc_latent'].grad,record['exit'])
 row_dx=latent_backward(record['latent'],row_dy)
 doc_dx=indexed_backward(row_dx,record['entry'])
 record['selected'].backward(doc_dx)
