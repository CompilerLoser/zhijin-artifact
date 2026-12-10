# MIT License
# 
# Copyright (c) 2025 brwa-cartesia
# 
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
# 
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
# 
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
# 
"""Packed H-Net dynamic core mathematical reference, NOT a complete H-Net LM.

Routing/Select/EMA/STE/aux equations follow goombalab/hnet commit
3673fe1217ebeb0d1438c7c71d58d32bdd190ec2 (materials/hnet, MIT LICENSE).
Input is encoder hidden states. Outer Mamba encoder/decoder, width transitions,
LM head, optimized scan and inference cache are deliberately outside this core.
The latent block is a small research RMSNorm/causal-MHA/SwiGLU block.
"""
import os
import torch
from torch import nn
from torch.nn import functional as F


class StraightThroughOne(torch.autograd.Function):
    @staticmethod
    def forward(ctx, p):
        return torch.ones_like(p)

    @staticmethod
    def backward(ctx, grad):
        return grad


def ema_scan(values, probabilities, lengths):
    """s_j=(1-p_j)*s_(j-1)+p_j*v_j; s_-1=0 for EACH document.

    Official scan has dt=-log(1-p), A=-1, x=v/dt, B=p, C=1;
    exp(dt*A)=1-p and dt*B*x=p*v. Match its FP32 p clamp.
    This reference does not emulate its BF16 kernel roundoff.
    """
    p = probabilities.float().clamp(1e-4, 1-1e-4).to(values.dtype)
    rows=[]; start=0
    for length in lengths:
        state=torch.zeros_like(values[0])
        for j in range(start, start+int(length)):
            state=(1-p[j])*state+p[j]*values[j]
            rows.append(state)
        start+=int(length)
    return torch.stack(rows)


class LatentAttention(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        assert width % heads == 0
        self.heads=heads
        # hnet_1stage_L latent stage: head_dim96, rotary_dim48 (half head).
        # Tiny head_dim8 -> rotary_dim4; NeoX split halves, base10000.
        self.rotary_dim=(width//heads//4)*2
        if self.rotary_dim < 2: raise ValueError('head width must be >=4')
        self.rotary_base=10000.0
        self.register_buffer('inv_freq', self.rotary_base ** (-torch.arange(0,self.rotary_dim,2).float()/self.rotary_dim), persistent=False)
        self.norm1=nn.RMSNorm(width, eps=1e-5)
        self.qkv=nn.Linear(width,3*width,bias=False)
        self.out=nn.Linear(width,width,bias=False)
        self.norm2=nn.RMSNorm(width,eps=1e-5)
        # Official SwiGLU default 8D/3 rounded up to a multiple of128.
        intermediate=((int(8*width/3)+127)//128)*128
        self.up=nn.Linear(width,2*intermediate,bias=False)
        self.down=nn.Linear(intermediate,width,bias=False)
        self.final_norm=nn.RMSNorm(width,eps=1e-5)

    def rope(self,t):
        # [heads, selected_positions, head_dim]; positions reset per doc.
        phase=torch.arange(t.shape[1],device=t.device).float()[:,None]*self.inv_freq[None,:]
        c,s=phase.cos().to(t.dtype),phase.sin().to(t.dtype)
        a,b=t[...,:self.rotary_dim].chunk(2,-1)
        return torch.cat((a*c-b*s,a*s+b*c,t[...,self.rotary_dim:]),-1)

    def document(self,z):
        n=z.shape[0]
        q,k,v=self.qkv(self.norm1(z)).reshape(n,3,self.heads,-1).permute(1,2,0,3).unbind(0)
        a=F.scaled_dot_product_attention(self.rope(q),self.rope(k),v,is_causal=True,dropout_p=0.)
        z=z+self.out(a.transpose(0,1).reshape(n,-1))
        value,gate=self.up(self.norm2(z)).chunk(2,-1)
        return self.final_norm(z+self.down(F.silu(gate)*value))

    def forward(self,x,lengths):
        compute=getattr(self,'_compiled_document',self.document)
        return torch.cat([compute(z) for z in x.split(lengths)])


class HNetCore(nn.Module):
    def __init__(self,width=16,heads=2,target_ratio=4.,ema_kernel=None):
        super().__init__()
        if target_ratio<=1:raise ValueError('target_ratio must exceed one')
        self.target_ratio=target_ratio
        self.ema_kernel=ema_kernel or os.environ.get('CFP_HNET_EMA_KERNEL','auto')
        assert self.ema_kernel in ('python','official','auto')
        self.q_proj_layer=nn.Linear(width,width,bias=False)
        self.k_proj_layer=nn.Linear(width,width,bias=False)
        with torch.no_grad():
            self.q_proj_layer.weight.copy_(torch.eye(width))
            self.k_proj_layer.weight.copy_(torch.eye(width))
        self.latent=LatentAttention(width,heads)
        self.residual_proj=nn.Linear(width,width,dtype=torch.float32)
        nn.init.zeros_(self.residual_proj.weight)
        # As upstream HNet.__init__, bias retains nn.Linear initialization.

    @property
    def ema_kernel_identity(self):
        if self.ema_kernel=='python' or (self.ema_kernel=='auto' and not next(self.parameters()).is_cuda):return 'python-loop-v1'
        from models.hnet_scan import IDENTITY
        return IDENTITY

    def scan(self,values,probabilities,lengths):
        if self.ema_kernel_identity=='python-loop-v1':return ema_scan(values,probabilities,lengths)
        from models.hnet_scan import official_ema
        return official_ema(values,probabilities,lengths)

    def route(self,x,lengths):
        q=F.normalize(self.q_proj_layer(x[:-1]),dim=-1)
        k=F.normalize(self.k_proj_layer(x[1:]),dim=-1)
        p=F.pad(((1-(q*k).sum(-1))/2).clamp(0,1),(1,0),value=1.)
        starts=torch.tensor([0]+list(torch.tensor(lengths).cumsum(0).tolist())[:-1],device=x.device)
        p=p.index_fill(0,starts,1.)
        probs=torch.stack((1-p,p),-1)
        selected_idx=probs.argmax(-1)  # exact tie chooses nonboundary
        mask=selected_idx==1
        selected_probs=probs.gather(-1,selected_idx[:,None])
        return probs,mask,selected_probs

    def forward(self,x,lengths):
        lengths=[int(n) for n in lengths]
        if not lengths or min(lengths)<1 or sum(lengths)!=len(x):
            raise ValueError('lengths must describe nonempty packed documents')
        probs,mask,selected_probs=self.route(x,lengths)
        counts=[int(m.sum()) for m in mask.split(lengths)]
        selected=x[mask]
        latent=self.latent(selected,counts)
        scanned=self.scan(latent,probs[mask,1],counts)
        restored=scanned[mask.long().cumsum(0)-1]
        residual=self.residual_proj(x.to(self.residual_proj.weight.dtype))
        out=(restored.to(residual.dtype)*StraightThroughOne.apply(selected_probs)+residual).to(x.dtype)
        f=mask.float().mean();p=probs[:,1].float().mean();n=self.target_ratio
        aux=((1-f)*(1-p)+f*p*(n-1))*n/(n-1)
        return dict(output=out,boundary_prob=probs,boundary_mask=mask,
                    selected_probs=selected_probs,selected_counts=counts,
                    latent=latent,ema=scanned,aux_loss=aux)
