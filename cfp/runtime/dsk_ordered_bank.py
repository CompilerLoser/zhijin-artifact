"""DSK-only monotone anchor ownership, variable splits, no count/ID exchange."""
from types import SimpleNamespace
import torch
import torch.distributed as dist
IDENTITY='dsk-ordered-bank-v1'
def forward(output,rows,ends,total_tokens,strategy,group=None):
 assert strategy in ('flat','grouped')
 world=dist.get_world_size(group);rank=dist.get_rank(group);anchors=ends.tolist();k=len(anchors)
 assert all(a<b for a,b in zip(anchors,anchors[1:]))
 block=(total_tokens+world-1)//world if strategy=='grouped' else (k+world-1)//world
 owners=[min(world-1,(a if strategy=='grouped' else i)//block) for i,a in enumerate(anchors)] if k else []
 assert owners==sorted(owners)
 counts=[owners.count(i) for i in range(world)];m=counts[rank];lo=sum(counts[:rank])
 assert rows.tolist()==list(range(lo,lo+m)) and len(output)==m
 dim=output.shape[1];flat=output.new_empty((k,dim))
 if k:dist.all_to_all_single(flat,output.detach().repeat(world,1).contiguous(),counts,[m]*world,group=group)
 record=SimpleNamespace(counts=counts,local_rows=m,dim=dim,group=group,total_rows=k)
 item=output.element_size()
 record.communication=dict(recipe=IDENTITY,counts=counts,owner_monotone=True,local_interval=[lo,lo+m],count_ID_collectives=0,
  forward_value_collectives=int(k>0),backward_value_collectives=int(k>0),
  forward_peer_tx_bytes=m*(world-1)*dim*item,forward_peer_rx_bytes=(k-m)*dim*item,
  backward_peer_tx_bytes=(k-m)*dim*4,backward_peer_rx_bytes=m*(world-1)*dim*4,
  forward_tensor_send_bytes=m*world*dim*item,backward_tensor_send_bytes=k*dim*4,
  note='Peer payload excludes self; tensor send includes self. No NCCL protocol/header byte estimate; owner CPU metadata and local backward sum execute each invocation.')
 return flat.detach().requires_grad_(True),record
def backward(gradient,record):
 r=record;world=dist.get_world_size(r.group);m=r.local_rows
 if not r.total_rows:return gradient.new_empty((0,r.dim))
 received=gradient.new_empty((world*m,r.dim))
 dist.all_to_all_single(received,gradient.contiguous(),[m]*world,r.counts,group=r.group)
 return received.reshape(world,m,r.dim).sum(0)
