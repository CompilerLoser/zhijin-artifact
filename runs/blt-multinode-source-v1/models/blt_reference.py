# Copyright (c) Meta Platforms, Inc. and affiliates.
# Mathematical adaptation of facebookresearch/blt bbc205c2b7feae2b66c3c76912432002285db559.
# Original license: materials/blt/LICENSE (FAIR noncommercial research license).
"""Tiny connected BLT core; explicit dynamic patches, no entropy model/weights.

Supported policy: dynamic nb_boe=0, first patch=1, include_next_token=True;
encoder/decoder one TransformerBlock; global stack defaults to one independent block, mean-pool initialized encoder
cross attention, decoder cross attention, k=1, no hash/ngram tables, dropout0.
Inputs are already encoded BLT IDs (byte+4, BOS1/EOS2); docs execute independently.
"""
import torch
from torch import nn
from torch.nn import functional as F


def patch_ids(lengths,n):
    ends=lengths.cumsum(0)
    return (torch.arange(n,device=lengths.device)[:,None]>=ends[None,:]).sum(-1)


def patch_mask(q_ids,kv_ids,window=None):
    if window is None:return q_ids[:,None]==kv_ids[None,:]
    if window<1:raise ValueError('window must be positive or None')
    return (kv_ids[None,:]<=q_ids[:,None]) & (q_ids[:,None]<kv_ids[None,:]+window)


def mean_pool(x,ids,count):
    # Official patch_reduce(mean, include_self=False), including empty final slot.
    return torch.zeros(count,x.shape[-1],device=x.device,dtype=x.dtype).scatter_reduce(
        0,ids[:,None].expand_as(x),x,reduce='mean',include_self=False)


class Attention(nn.Module):
    def __init__(self,width,heads,rotary):
        super().__init__();self.heads=heads;self.head_dim=width//heads;self.rotary=rotary
        assert width%heads==0 and self.head_dim%2==0
        self.wq=nn.Linear(width,width,bias=False);self.wk=nn.Linear(width,width,bias=False)
        self.wv=nn.Linear(width,width,bias=False);self.wo=nn.Linear(width,width,bias=False)
        self.register_buffer('inv_freq',10000.**(-torch.arange(0,self.head_dim,2).float()/self.head_dim),persistent=False)

    def rope(self,x):
        # Official full-head adjacent-pair RoPE; NOT H-Net split-half RoPE.
        phase=torch.arange(x.shape[1],device=x.device).float()[:,None]*self.inv_freq
        c,s=phase.cos(),phase.sin();a,b=x[...,0::2],x[...,1::2]
        return torch.stack((a*c-b*s,a*s+b*c),-1).flatten(-2).to(x.dtype)

    def forward(self,x,kv,mask):
        def heads(t):return t.reshape(len(t),self.heads,self.head_dim).transpose(0,1)
        q,k,v=heads(self.wq(x)),heads(self.wk(kv)),heads(self.wv(kv))
        if self.rotary:q,k=self.rope(q),self.rope(k)
        y=F.scaled_dot_product_attention(q,k,v,attn_mask=mask,dropout_p=0.)
        return self.wo(y.transpose(0,1).reshape(len(x),-1))


class Block(nn.Module):
    def __init__(self,width,heads):
        super().__init__();self.attn=Attention(width,heads,True)
        self.n1=nn.RMSNorm(width,eps=1e-5);self.n2=nn.RMSNorm(width,eps=1e-5)
        # Official FFN int(8D/3) rounded to multiple_of; tiny configurable multiple=8.
        mid=((int(8*width/3)+7)//8)*8
        self.w1=nn.Linear(width,mid,bias=False);self.w3=nn.Linear(width,mid,bias=False);self.w2=nn.Linear(mid,width,bias=False)

    def forward(self,x,window=None):
        pos=torch.arange(len(x),device=x.device)
        mask=pos[:,None]>=pos[None,:]
        if window is not None:mask &= pos[:,None]-pos[None,:]<window
        z=self.n1(x);x=x+self.attn(z,z,mask);z=self.n2(x)
        return x+self.w2(F.silu(self.w1(z))*self.w3(z))


class Cross(nn.Module):
    def __init__(self,width,heads):
        super().__init__();self.nq=nn.RMSNorm(width,eps=1e-5);self.nkv=nn.RMSNorm(width,eps=1e-5)
        self.attn=Attention(width,heads,False)

    def forward(self,x,kv,mask):
        # Upstream CrossAttention returns x+attention; caller adds x again.
        return x+self.attn(self.nq(x),self.nkv(kv),mask)


class BLTCore(nn.Module):
    def __init__(self,width=16,heads=2,encoder_window=None,decoder_window=None,local_window=64,global_layers=1):
        super().__init__();self.encoder_window=encoder_window;self.decoder_window=decoder_window;self.local_window=local_window
        self.embedding=nn.Embedding(260,width)
        if global_layers<1:raise ValueError('global_layers must be positive')
        self.encoder=Block(width,heads);self.global_block=Block(width,heads)
        self.global_blocks_extra=nn.ModuleList([Block(width,heads) for _ in range(global_layers-1)])
        self.decoder=Block(width,heads)
        self.pool_projection=nn.Linear(width,width,bias=False)  # cross_attn_init_by_pooling=True
        self.encoder_cross=Cross(width,heads);self.decoder_cross=Cross(width,heads)
        self.final_norm=nn.RMSNorm(width,eps=1e-5);self.output=nn.Linear(width,260,bias=False)

    @property
    def global_stack(self):
        return (self.global_block,*self.global_blocks_extra)

    def document(self,tokens,lengths):
        n=len(tokens);p=torch.as_tensor(lengths,device=tokens.device,dtype=torch.long)
        if len(p)<2 or int(p[0])!=1 or (p<=0).any() or int(p.sum())!=n+1:
            raise ValueError('Dynamic patches require positive lengths, first=1, sum=N+1 (next-token slot)')
        if (tokens<0).any() or (tokens>=260).any():raise ValueError('BLT token IDs out of range')
        # Internal EOS would require extra document masks; require explicit split.
        if (tokens[:-1]==2).any():raise ValueError('Split at EOS before calling this reference')
        enc_ids=patch_ids(p,n);dec_ids=patch_ids(p[1:],n)
        patch_index=torch.arange(len(p),device=tokens.device)
        emask=patch_mask(patch_index,enc_ids,self.encoder_window)
        dmask=patch_mask(dec_ids,patch_index,self.decoder_window)
        h=self.encoder(self.embedding(tokens),self.local_window)
        pooled=self.pool_projection(mean_pool(h,enc_ids,len(p)))
        pooled=pooled+self.encoder_cross(pooled,h,emask)
        latent=pooled
        for block in self.global_stack:latent=block(latent)
        z=h+self.decoder_cross(h,latent,dmask)
        logits=self.output(self.final_norm(self.decoder(z,self.local_window))).float()
        return logits,dict(encoder_patch_ids=enc_ids,decoder_patch_ids=dec_ids,
                           encoder_cross_mask=emask,decoder_cross_mask=dmask,latent=latent)

    def forward(self,tokens,document_lengths,patch_lengths):
        lengths=[int(n) for n in document_lengths]
        if not lengths or min(lengths)<1 or sum(lengths)!=len(tokens) or len(lengths)!=len(patch_lengths):
            raise ValueError('one patch-length list per nonempty packed document required')
        rows=[];metadata=[];start=0
        for n,p in zip(lengths,patch_lengths):
            out,meta=self.document(tokens[start:start+n],p);start+=n;rows.append(out);metadata.append(meta)
        return dict(logits=torch.cat(rows),documents=metadata)


def next_byte_loss(logits,tokens,document_lengths):
    """logit[t] predicts token[t+1]; omit every document's final position."""
    loss=logits.new_zeros(());count=0;start=0
    for n in document_lengths:
        n=int(n)
        if n>1:
            loss=loss+F.cross_entropy(logits[start:start+n-1],tokens[start+1:start+n],reduction='sum');count+=n-1
        start+=n
    if count==0:raise ValueError('no next-byte targets')
    return loss/count
