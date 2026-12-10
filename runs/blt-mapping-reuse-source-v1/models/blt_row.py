"""Thin local-query BLT Block math using existing weights and ORIGINAL positions."""
import torch
from torch.nn import functional as F


def rotate(attn,x,positions):
    phase=positions.float()[:,None]*attn.inv_freq[None,:]
    c,s=phase.cos(),phase.sin();a,b=x[...,0::2],x[...,1::2]
    return torch.stack((a*c-b*s,a*s+b*c),-1).flatten(-2).to(x.dtype)


def block_queries(block,values,qindex,qpos,kpos,mask):
    # Norm and Q/K/V weights are the serial Block's exact modules. Only Q and
    # residual/FFN rows are local; K/V comes from deduplicated document halo.
    if len(qindex)==0:
        return values.new_zeros((0,values.shape[1]))+values.sum()*0+sum(p.sum()*0 for p in block.parameters())
    current=values[qindex];norm=block.n1(values);attn=block.attn
    def heads(x):return x.reshape(len(x),attn.heads,attn.head_dim).transpose(0,1)
    q=rotate(attn,heads(attn.wq(norm[qindex])),qpos)
    k=rotate(attn,heads(attn.wk(norm)),kpos);v=heads(attn.wv(norm))
    out=F.scaled_dot_product_attention(q,k,v,attn_mask=mask,dropout_p=0.)
    h=current+attn.wo(out.transpose(0,1).reshape(len(qindex),-1));z=block.n2(h)
    return h+block.w2(F.silu(block.w1(z))*block.w3(z))
