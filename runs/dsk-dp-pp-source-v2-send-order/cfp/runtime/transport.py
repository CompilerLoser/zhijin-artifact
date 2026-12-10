"""Explicit counts -> IDs -> fixed-width rows; backward never calls autograd hooks."""
from dataclasses import dataclass
import torch
import torch.distributed as dist


@dataclass
class TransferRecord:
    unique_ids: torch.Tensor
    local_mask: torch.Tensor
    request_order: torch.Tensor
    incoming_ids: torch.Tensor
    send_counts: list
    recv_counts: list
    source_lo: int
    source_rows: int
    value_element_size: int = 4
    group: object = None


def owner(ids, total, world):
    # Balanced contiguous slices with ceil-sized blocks, same rule for source and anchor.
    return torch.div(ids,(total+world-1)//world,rounding_mode='floor').clamp(max=world-1)


def fetch(source, unique_ids, total,group=None):
    rank,world=dist.get_rank(group),dist.get_world_size(group)
    width=source.shape[1]; block=(total+world-1)//world; lo=rank*block
    owners=owner(unique_ids,total,world)
    local_mask=owners==rank
    order=torch.where(~local_mask)[0]  # sorted IDs imply sorted source owners
    ids=unique_ids[order].contiguous()
    counts=torch.bincount(owners[order],minlength=world)
    received_counts=torch.empty_like(counts)
    dist.all_to_all_single(received_counts,counts,group=group)
    send=counts.tolist(); recv=received_counts.tolist()
    incoming=torch.empty(sum(recv),dtype=torch.long,device=source.device)
    dist.all_to_all_single(incoming,ids,recv,send,group=group)
    responses=source[incoming-lo].contiguous()
    values=torch.empty((sum(send),width),device=source.device,dtype=source.dtype)
    dist.all_to_all_single(values,responses,send,recv,group=group)
    result=torch.empty((unique_ids.numel(),width),device=source.device,dtype=source.dtype)
    result[local_mask]=source[unique_ids[local_mask]-lo]
    result[order]=values
    return result.detach().requires_grad_(True), TransferRecord(unique_ids,local_mask,order,incoming,send,recv,lo,source.shape[0],source.element_size(),group)


def fetch_backward(gradient,record):
    if gradient.dtype in (torch.bfloat16,torch.float16):gradient=gradient.float()
    r=record
    group=r.group
    if isinstance(r,LocalTransferRecord):
        result=torch.zeros((r.source_rows,gradient.shape[1]),device=gradient.device,dtype=gradient.dtype)
        result.index_add_(0,r.unique_ids,gradient)
        return result
    outgoing=gradient[r.request_order].contiguous()
    incoming=torch.empty((sum(r.recv_counts),gradient.shape[1]),device=gradient.device,dtype=gradient.dtype)
    dist.all_to_all_single(incoming,outgoing,r.recv_counts,r.send_counts,group=group)
    result=torch.zeros((r.source_rows,gradient.shape[1]),device=gradient.device,dtype=gradient.dtype)
    result.index_add_(0,r.unique_ids[r.local_mask]-r.source_lo,gradient[r.local_mask])
    result.index_add_(0,r.incoming_ids-r.source_lo,incoming)
    return result


def gather_output(y, row_ids, count,group=None):
    # Shared Ungroup to replicated flat interface, transmitted once per other rank.
    world=dist.get_world_size(group)
    n=torch.tensor([len(row_ids)],device=y.device,dtype=torch.long)
    ns=[torch.empty_like(n) for _ in range(world)]
    dist.all_gather(ns,n,group=group)
    counts=[int(t.item()) for t in ns]
    out_ids=torch.empty(sum(counts),device=y.device,dtype=torch.long)
    dist.all_to_all_single(out_ids,row_ids.repeat(world),counts,[len(row_ids)]*world,group=group)
    out=torch.empty((sum(counts),y.shape[1]),device=y.device,dtype=y.dtype)
    dist.all_to_all_single(out,y.detach().repeat(world,1),counts,[len(row_ids)]*world,group=group)
    flat=torch.empty((count,y.shape[1]),device=y.device,dtype=y.dtype)
    flat[out_ids]=out
    return flat


def gather_backward(flat_grad,row_ids,group=None):
    # Sum consumer adjoints first; one reverse conversion across replicas.
    total=flat_grad.float().contiguous().clone() if flat_grad.dtype in (torch.bfloat16,torch.float16) else flat_grad.contiguous().clone()
    dist.all_reduce(total,group=group)
    return total[row_ids]

@dataclass
class IndexedTransferRecord:
    local_mask: torch.Tensor
    request_order: torch.Tensor
    local_positions: torch.Tensor
    incoming_positions: torch.Tensor
    send_counts: list
    recv_counts: list
    source_rows: int
    value_element_size: int = 4
    group: object = None


def fetch_indexed(source,source_ids,requested,owner_map,group=None):
    """Same protocol for noncontiguous grouped output ownership -> flat row shard."""
    rank=dist.get_rank(group);world=dist.get_world_size(group)
    owners=owner_map[requested]; local=owners==rank
    order=torch.where(~local)[0]
    order=order[torch.argsort(owners[order],stable=True)]
    counts=torch.bincount(owners[order],minlength=world)
    received=torch.empty_like(counts);dist.all_to_all_single(received,counts,group=group)
    send=counts.tolist();recv=received.tolist()
    incoming=torch.empty(sum(recv),device=source.device,dtype=torch.long)
    dist.all_to_all_single(incoming,requested[order].contiguous(),recv,send,group=group)
    incoming_positions=torch.searchsorted(source_ids,incoming)
    local_positions=torch.searchsorted(source_ids,requested[local])
    values=torch.empty((sum(send),source.shape[1]),device=source.device,dtype=source.dtype)
    dist.all_to_all_single(values,source[incoming_positions].contiguous(),send,recv,group=group)
    result=torch.empty((len(requested),source.shape[1]),device=source.device,dtype=source.dtype)
    result[local]=source[local_positions];result[order]=values
    return result.detach().requires_grad_(True),IndexedTransferRecord(local,order,local_positions,incoming_positions,send,recv,len(source),source.element_size(),group)


def indexed_backward(gradient,r):
    group=r.group
    if gradient.dtype in (torch.bfloat16,torch.float16):gradient=gradient.float()
    incoming=torch.empty((sum(r.recv_counts),gradient.shape[1]),device=gradient.device,dtype=gradient.dtype)
    dist.all_to_all_single(incoming,gradient[r.request_order].contiguous(),r.recv_counts,r.send_counts,group=group)
    result=torch.zeros((r.source_rows,gradient.shape[1]),device=gradient.device,dtype=gradient.dtype)
    result.index_add_(0,r.local_positions,gradient[r.local_mask])
    result.index_add_(0,r.incoming_positions,incoming)
    return result

@dataclass
class LocalTransferRecord:
    unique_ids: torch.Tensor
    source_rows: int
    value_element_size: int = 4
    group: object = None
