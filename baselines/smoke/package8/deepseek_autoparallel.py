"""Complete CSA graph with native, visible padded batched expert matmuls.

Capacity is frozen from all prescribed token inputs before paired measurements.
Sort, dispatch, padding, expert computation and recovery execute on every call.
The returned overflow count makes an undersized-capacity execution invalid.
"""
import torch
from torch.nn import functional as F
from deepseek_torch import DeepSeekCSALayer


def padded_experts(x,selected,weights,gate,up,down,capacity,limit=10.):
    experts,hidden,intermediate=gate.shape
    slots=selected.shape[1];appearances=selected.numel()
    ids,order=torch.sort(selected.reshape(-1),stable=True)
    counts=torch.zeros(experts,device=x.device,dtype=torch.int64).scatter_add(
        0,ids,torch.ones_like(ids))
    starts=torch.cumsum(counts,0)-counts
    positions=torch.arange(appearances,device=x.device)-starts[ids]
    # Clamping only defines a safe failed run. The caller rejects any overflow;
    # accepted runs have a unique (expert, position) slot for each appearance.
    target=ids*capacity+positions.clamp(max=capacity-1)
    rows=order//slots
    values=x.float()[rows].to(x.dtype)
    padded=torch.zeros((experts*capacity,hidden),device=x.device,dtype=x.dtype).index_copy(0,target,values)
    routing=torch.zeros(experts*capacity,device=x.device,dtype=torch.float32).index_copy(
        0,target,weights.reshape(-1)[order])
    padded=padded.reshape(experts,capacity,hidden)
    g=torch.bmm(padded,gate).float().clamp(max=limit)
    u=torch.bmm(padded,up).float().clamp(-limit,limit)
    middle=(F.silu(g)*u*routing.reshape(experts,capacity,1)).to(x.dtype)
    transformed=torch.bmm(middle,down).float().reshape(experts*capacity,hidden)[target]
    output=torch.zeros(x.shape,device=x.device,dtype=torch.float32).index_add(0,rows,transformed)
    return output.to(x.dtype),(counts.max()-capacity).clamp(min=0)


class DeepSeekAutoParallelLayer(DeepSeekCSALayer):
    def __init__(self,*args,capacity,**kwargs):
        super().__init__(*args,**kwargs)
        self.capacity=capacity

    def moe_with_overflow(self,x,tokens):
        from deepseek_torch import fp32_mm
        p,c=self.p,self.c
        scores=self.softplus(fp32_mm(x,p['moe__gate'].to(x.dtype))).sqrt()
        selected=self.hashes[tokens]
        weights=scores.gather(-1,selected)
        weights=weights/weights.sum(-1,keepdim=True)*c['route_scale']
        routed,overflow=padded_experts(x,selected,weights,
            p['moe__experts__gate'].to(x.dtype),p['moe__experts__up'].to(x.dtype),
            p['moe__experts__down'].to(x.dtype),self.capacity,c['swiglu_limit'])
        gate=(x@p['moe__shared__gate'].to(x.dtype)).float().clamp(max=c['swiglu_limit'])
        up=(x@p['moe__shared__up'].to(x.dtype)).float().clamp(-c['swiglu_limit'],c['swiglu_limit'])
        shared=(F.silu(gate)*up).to(x.dtype)@p['moe__shared__down'].to(x.dtype)
        return routed+shared,overflow

    def forward(self,x,tokens,starts):
        z,post,comb=self.hc_pre('hc_attn__',x)
        update,kl=self.attention(self.rms(z,self.p['attn_norm']),starts)
        x=self.hc_post(update,x,post,comb)
        z,post,comb=self.hc_pre('hc_ffn__',x)
        update,overflow=self.moe_with_overflow(self.rms(z,self.p['ffn_norm']),tokens)
        return self.hc_post(update,x,post,comb),kl,overflow


def install_dtype_matmul_strategies():
    """Reuse native mm/bmm layout rules for their FP32-output overloads."""
    from torch.distributed.tensor import DTensor
    from torch.distributed.tensor._ops.utils import register_op_strategy
    propagator=DTensor._op_dispatcher.sharding_propagator
    for packet in (torch.ops.aten.mm,torch.ops.aten.bmm):
        target=packet.dtype
        original=packet.default
        if target in propagator.op_strategy_funcs or target in propagator.op_single_dim_strategy_funcs:
            continue
        if original in propagator.op_single_dim_strategy_funcs:
            propagator.op_single_dim_strategy_funcs[target]=propagator.op_single_dim_strategy_funcs[original]
            schemas=propagator.op_to_schema_info_for_single_dim_strategy
            if original in schemas:schemas[target]=schemas[original]
        else:
            register_op_strategy(target,schema_info=propagator.op_to_schema_info.get(original))(
                propagator.op_strategy_funcs[original])
