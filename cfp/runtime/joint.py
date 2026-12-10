"""Two independent flat consumers; requested interfaces share one conversion."""
from dataclasses import dataclass
import torch
import torch.distributed as dist
from models.dsk_compress import metadata
from cfp.runtime.transport import owner,fetch,fetch_backward,gather_output,gather_backward,fetch_indexed,indexed_backward

@dataclass(frozen=True)
class JointPlan:
    organization: str
    consumers: tuple  # each 'row' or 'replicated'
    world_size: int
    grouping_offset: tuple=(-7,0)

@dataclass
class JointRecord:
    values: torch.Tensor
    output: torch.Tensor
    source_transfer: object
    row_ids: torch.Tensor
    converted: dict
    total_rows: int


def forward(plan,model,source,lengths):
    rank=dist.get_rank();world=plan.world_size;n=sum(lengths)
    pos,ends,ids,mask=metadata(lengths,source.device)
    rows=torch.arange(len(ends),device=source.device)
    assignments=owner(ends,n,world) if plan.organization=='grouped' else owner(rows,len(ends),world)
    row_ids=rows[assignments==rank]; ids=ids[row_ids];mask=mask[row_ids]
    unique=torch.unique(ids[mask],sorted=True)
    inverse=torch.zeros_like(ids);inverse[mask]=torch.searchsorted(unique,ids[mask])
    values,tr=fetch(source,unique,n)
    y=model(values,inverse,mask,pos[ends[row_ids]])
    converted={}
    # Fixed interface order shared by all ranks, independent of local population.
    for interface in ['row','replicated']:
        if interface not in plan.consumers:continue
        if interface=='replicated':
            flat=gather_output(y,row_ids,len(ends)).detach().requires_grad_(True)
            converted[interface]=(flat,rows,None)
        else:
            targets=rows[owner(rows,len(ends),world)==rank]
            if plan.organization=='flat':
                flat=y.detach().requires_grad_(True);record=None
            else:flat,record=fetch_indexed(y.detach(),row_ids,targets,assignments)
            converted[interface]=(flat,targets,record)
    return JointRecord(values,y,tr,row_ids,converted,len(ends))


def consumer_vjp(plan,record):
    losses=[]
    for branch,interface in enumerate(plan.consumers):
        flat,ids,_=record.converted[interface]
        denom=plan.world_size if interface=='replicated' else 1
        if branch==0:
            coords=ids[:,None]*flat.shape[1]+torch.arange(flat.shape[1],device=flat.device)[None]
            loss=.5*(flat*torch.cos(coords*.37)).sum()/denom
        else:loss=.25*flat.square().sum()/denom
        losses.append(loss)
    leaves=[record.converted[k][0] for k in record.converted]
    gradients=torch.autograd.grad(sum(losses),leaves)
    return dict(zip(record.converted,gradients)),sum(losses).detach()


def backward(plan,record,model,gradients):
    dy=torch.zeros_like(record.output)
    for interface,(flat,ids,conversion) in record.converted.items():
        if interface=='replicated':dy.add_(gather_backward(gradients[interface],record.row_ids))
        elif conversion is None:dy.add_(gradients[interface])
        else:dy.add_(indexed_backward(gradients[interface],conversion))
    grads=torch.autograd.grad(record.output,(record.values,*model.parameters()),dy)
    dx=fetch_backward(grads[0],record.source_transfer)
    for p,g in zip(model.parameters(),grads[1:]):
        g=g.contiguous();dist.all_reduce(g);p.grad=g
    return dx
