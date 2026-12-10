"""Capacity-free sorted expert dispatch shared by the Torch adapters.

The numerical path follows the current V4 layer: clipped FP32 SwiGLU, routing
weights before the BF16 down projection, FP32 accumulation of appearances.
Global selections and normalization are supplied by the visible layer graph.
Explicit expert IDs allow ordinary expert-axis partitioning without selecting
again inside a local shard. The output is a FP32 partial sum; the caller casts
to the model dtype after the framework's required reduction.
"""
import torch
from torch.nn import functional as F


def routed_grouped_swiglu(x,selected,weights,expert_ids,gate,up,down,limit=10.0):
    from grouped_gemm.ops import gmm
    if x.ndim!=2 or selected.shape!=weights.shape or selected.shape[0]!=x.shape[0]:
        raise ValueError('Expected hidden rows and matching global route slots.')
    if (expert_ids.ndim!=1 or gate.shape!=up.shape or gate.shape[0]!=expert_ids.numel()
            or down.shape!=(gate.shape[0],gate.shape[2],gate.shape[1])):
        raise ValueError('Expert IDs and local gate/up/down matrix shapes disagree.')
    if any(v.dtype!=x.dtype for v in (gate,up,down)):
        raise ValueError('Cast FP32 master parameters in the visible graph before this numerical kernel.')
    slots=selected.shape[-1]
    with torch.no_grad():
        active=(selected>=expert_ids[0])&(selected<=expert_ids[-1])
        appearances=active.reshape(-1).nonzero(as_tuple=True)[0]
        local_ids=selected.reshape(-1)[appearances]-expert_ids[0]
        order=torch.argsort(local_ids,stable=True)
        appearances=appearances[order]
        rows=appearances//slots
        counts=torch.bincount(local_ids,minlength=expert_ids.numel()).cpu().to(torch.int64)
    if appearances.numel()==0:
        # Empty local expert ranges still have well-defined zero adjoints for
        # every tensor argument; no capacity, route dropping or padded work.
        zero=sum(v.reshape(-1)[0].float()*0 for v in (weights,gate,up,down))
        return x.float()*0+zero
    hidden=x.float()[rows].to(x.dtype)
    gating=gmm(hidden,gate.contiguous(),counts).float()
    values=gmm(hidden,up.contiguous(),counts).float()
    if limit>0:
        gating=gating.clamp(max=limit);values=values.clamp(min=-limit,max=limit)
    intermediate=(F.silu(gating)*values*weights.reshape(-1)[appearances,None]).to(x.dtype)
    transformed=gmm(intermediate,down.contiguous(),counts).float()
    output=torch.zeros((x.shape[0],down.shape[-1]),dtype=torch.float32,device=x.device)
    return output.index_add(0,rows,transformed)


def routed_loop_reference(x,selected,weights,expert_ids,gate,up,down,limit=10.0):
    """Independent per-expert matmuls for bounded numerical diagnostics."""
    output=x.float()*0
    for local,global_id in enumerate(expert_ids.detach().cpu().tolist()):
        rows,choices=(selected==global_id).nonzero(as_tuple=True)
        hidden=x.float()[rows].to(x.dtype)
        gating=(hidden@gate[local]).float();values=(hidden@up[local]).float()
        if limit>0:
            gating=gating.clamp(max=limit);values=values.clamp(min=-limit,max=limit)
        intermediate=(F.silu(gating)*values*weights[rows,choices,None]).to(x.dtype)
        contribution=(intermediate@down[local]).float()
        output=output.index_add(0,rows,contribution)
    return output
