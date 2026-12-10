"""BLT cross subgraphs: fixed forward/reverse communication order; row->row.
No collective autograd hooks; transport.py is reused read-only.
"""
from dataclasses import dataclass
import torch
import torch.distributed as dist
from cfp.runtime.transport import owner,fetch,fetch_backward,fetch_indexed,indexed_backward

@dataclass(frozen=True)
class Plan:
    organization:str  # flat, grouped, flat_replicated
    side:str
    window:object


def row_ids(n,device):
    ids=torch.arange(n,device=device)
    return ids[owner(ids,n,dist.get_world_size())==dist.get_rank()]


def forward(plan,model,source,query,meta,source_replicated=False):
    world=dist.get_world_size();rank=dist.get_rank();device=source.device
    rows=torch.arange(meta['queries'],device=device)
    assignment=owner(meta['anchor'],meta['sources'],world) if plan.organization=='grouped' else owner(rows,len(rows),world)
    mine=rows[assignment==rank]
    # Regroup query VALUES precedes latent source retrieval. Encoder query is
    # pool-initialized directly at selected patch owner, so no input query tensor.
    qrecord=None;q=None
    if plan.side=='decoder':q,qrecord=fetch(query,mine,meta['queries'])
    needed=meta['mask'][mine].any(0)
    if plan.side=='encoder':needed |= meta['pool'][mine].any(0)
    ids=torch.arange(meta['sources'],device=device) if plan.organization=='flat_replicated' else torch.where(needed)[0]
    if source_replicated:
        values=source[ids].detach().requires_grad_(True);transfer=None
    else:values,transfer=fetch(source,ids,meta['sources'])
    y=model.local(values,q,mine,ids,meta)
    target=row_ids(meta['queries'],device)
    flat,conversion=fetch_indexed(y.detach(),mine,target,assignment)
    stats=dict(query_population=len(mine),source_local_rows=len(source),
        requested_unique_rows=len(ids),remote_source_rows=0 if transfer is None else sum(transfer.send_counts),
        query_regroup_remote_rows=0 if qrecord is None else sum(qrecord.send_counts),
        output_to_row_remote_rows=sum(conversion.send_counts),
        source_policy='existing replicated latent, local read only' if source_replicated else 'full source fetch explicitly counted' if plan.organization=='flat_replicated' else 'deduplicated requested source only',
        ordinary_block_replication_rows=0)
    return dict(flat=flat,y=y,values=values,query=q,transfer=transfer,qrecord=qrecord,conversion=conversion,stats=stats,source_ids=ids,source_rows=meta['sources'])


def backward(record,model,dy,reduce_parameters=True):
    # Fixed reverse: output-to-row, local VJP, source-adjoint, query-regroup-adjoint,
    # then exactly one SUM per replicated parameter. Empty ranks follow same order.
    local_dy=indexed_backward(dy,record['conversion'])
    inputs=[record['values']]+([] if record['query'] is None else [record['query']])+list(model.parameters())
    grads=torch.autograd.grad(record['y'],inputs,local_dy)
    if record['transfer'] is None:
        dx=grads[0].new_zeros((record['source_rows'],grads[0].shape[1]));dx.index_add_(0,record['source_ids'],grads[0])
    else:dx=fetch_backward(grads[0],record['transfer'])
    offset=1;dq=None
    if record['query'] is not None:
        dq=fetch_backward(grads[1],record['qrecord']);offset=2
    for param,grad in zip(model.parameters(),grads[offset:]):
        grad=grad.contiguous()
        if reduce_parameters:dist.all_reduce(grad)
        param.grad=grad
    return dx,dq
