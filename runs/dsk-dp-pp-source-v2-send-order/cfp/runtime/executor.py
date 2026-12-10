from dataclasses import dataclass, asdict
import torch
import torch.distributed as dist
from models.dsk_compress import metadata
from cfp.runtime.transport import owner, fetch, fetch_backward, gather_output, gather_backward


@dataclass(frozen=True)
class ExecutionPlan:
    organization: str
    world_size: int
    source_layout: str = 'ceil-contiguous-rows'
    output_layout: str = 'replicated-valid-flat'
    protocol: str = 'counts-ids-values'
    parameters: str = 'replicated-sum-grad'


@dataclass
class InvocationRecord:
    invocation: int
    row_ids: torch.Tensor
    values: torch.Tensor
    output: torch.Tensor
    transfer: object
    flat: torch.Tensor
    group: object = None


def forward(plan, model, source, lengths, invocation,group=None):
    n=sum(lengths); rank=dist.get_rank(group)
    pos,ends,ids,mask=metadata(lengths,source.device)
    rows=torch.arange(len(ends),device=source.device)
    assignment=owner(ends,n,plan.world_size) if plan.organization=='grouped' else owner(rows,len(ends),plan.world_size)
    row_ids=rows[assignment==rank]
    ids=ids[row_ids]; mask=mask[row_ids]
    unique=torch.unique(ids[mask],sorted=True)
    inverse=torch.zeros_like(ids)
    inverse[mask]=torch.searchsorted(unique,ids[mask])
    values,transfer=fetch(source,unique,n,group=group)
    output=model(values,inverse,mask,pos[ends[row_ids]])
    flat=gather_output(output,row_ids,len(ends),group=group).detach().requires_grad_(True)
    return InvocationRecord(invocation,row_ids,values,output,transfer,flat,group)


def backward(record, model, flat_gradient):
    dy=gather_backward(flat_gradient,record.row_ids,group=record.group)
    grads=torch.autograd.grad(record.output,(record.values,*model.parameters()),dy)
    dx=fetch_backward(grads[0],record.transfer)
    for p,g in zip(model.parameters(),grads[1:]):
        g=g.contiguous()
        dist.all_reduce(g,group=record.group)
        if p.grad is None: p.grad=g
        else: p.grad.add_(g)
    return dx
