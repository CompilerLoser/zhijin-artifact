"""Complete CSA layer 2: mHC, compression/indexer, attention and hash-routed MoE.

R specializes the score domain to a declared packed-document layout. Input
values, compression, selection and routed computation are evaluated each call.
The harness checks the layout before execution; a changed layout needs a new
graph. Numerical attention and grouped experts are shared across O/R/N_sel.
"""
import numpy as np
import torch
from torch.nn import functional as F
from deepseek_layer_spec import parameter_specs,initialized_parameters,hash_table,rotary_frequency
from deepseek_grouped_mlp import routed_grouped_swiglu


class _LowPrecisionMatmul(torch.autograd.Function):
    """FP32 score accumulation with BF16 tensor-core adjoints.

The installed Torch mm/bmm dtype overloads implement the forward operation but
have no autograd formula. Keep the low-precision operands and make the adjoint
casts explicit, as in the existing low-precision-attention training adapter.
"""
    @staticmethod
    def forward(ctx,a,b):
        ctx.save_for_backward(a,b)
        if a.ndim==2:return torch.mm(a,b,out_dtype=torch.float32)
        return torch.bmm(a,b,out_dtype=torch.float32)

    @staticmethod
    def backward(ctx,grad):
        a,b=ctx.saved_tensors
        low=grad.to(a.dtype)
        da=torch.matmul(low,b.transpose(-1,-2)) if ctx.needs_input_grad[0] else None
        db=torch.matmul(a.transpose(-1,-2),low) if ctx.needs_input_grad[1] else None
        return da,db


def fp32_mm(a,b):
    if a.dtype==torch.float32:return a@b
    return _LowPrecisionMatmul.apply(a,b)


def fp32_bmm(a,b):
    if a.dtype==torch.float32:return torch.bmm(a,b)
    return _LowPrecisionMatmul.apply(a,b)


def indexed_attention(query,bank,indices,mask,sink):
    outputs=[];masses=[]
    heads,dim=query.shape[1:]
    for lo in range(0,query.shape[0],64):
        hi=min(lo+64,query.shape[0])
        values=bank.float()[indices[lo:hi]].to(bank.dtype)
        scores=fp32_bmm(query[lo:hi],values.transpose(1,2))
        logits=(scores*dim**-.5).masked_fill(~mask[lo:hi,None],-torch.inf)
        probabilities=torch.cat((logits,sink[None,:,None].expand(hi-lo,heads,1)),dim=-1).softmax(-1)[...,:-1]
        outputs.append(torch.bmm(probabilities.to(values.dtype),values))
        masses.append(probabilities.sum(1))
    return torch.cat(outputs),torch.cat(masses)


class DeepSeekCSALayer(torch.nn.Module):
    def __init__(self,configuration,document_lengths,program='O',device=None):
        super().__init__()
        if program not in ('O','R','N_sel'):raise ValueError(program)
        if not document_lengths or min(document_lengths)<4:raise ValueError('Each document needs a complete compression block.')
        self.c=dict(configuration);self.lengths=tuple(document_lengths);self.program=program
        self.tokens=sum(document_lengths)
        # Construct fixed document-domain metadata outside symbolic tracing.
        # In-place Python integer updates inside the traced loop can alias
        # the query and compressed-key counters in the pinned nnScaler FX.
        query_start=key_start=0;domains=[]
        for length in self.lengths:
            domains.append((query_start,query_start+length,key_start,key_start+length//4))
            query_start+=length;key_start+=length//4
        self.score_domains=tuple(domains)
        self.p=torch.nn.ParameterDict({name:torch.nn.Parameter(torch.empty(shape,device=device))
            for name,(shape,fill) in parameter_specs(self.c,program).items()})
        self.register_buffer('frequency',torch.from_numpy(rotary_frequency(self.c)).to(device))
        self.register_buffer('hashes',torch.from_numpy(hash_table(self.c)).to(device))
        self.register_buffer('expert_ids',torch.arange(self.c['experts'],device=device))

    def initialize(self,seed=1234):
        with torch.no_grad():
            for name,value in initialized_parameters(self.c,seed,self.program):
                self.p[name].copy_(torch.from_numpy(value).to(self.p[name].device))
        return self

    def rms(self,x,weight):
        value=x.float()
        return (value*torch.rsqrt((value*value).mean(-1,keepdim=True)+self.c['norm_eps'])*weight).to(x.dtype)

    def rotary(self,x,position,inverse=False):
        dim=self.c['rope_dim']
        angles=(position[:,None]*self.frequency).reshape((position.shape[0],)+(1,)*(x.ndim-2)+(dim//2,))
        if inverse:angles=-angles
        pair=x[...,-dim:].float().reshape(*x.shape[:-1],dim//2,2)
        real,imag=pair[...,0],pair[...,1]
        rotated=torch.stack((real*angles.cos()-imag*angles.sin(),real*angles.sin()+imag*angles.cos()),-1)
        return torch.cat((x[...,:-dim],rotated.reshape(*x.shape[:-1],dim).to(x.dtype)),-1)

    def coordinates(self,starts):
        token=torch.arange(self.tokens,device=starts.device)
        origins=torch.where(starts,token,0)
        return token-torch.cummax(origins,dim=0)[0],torch.cumsum(starts.to(torch.int64),dim=0)-1

    def compress(self,prefix,x,position):
        n=self.tokens;capacity=n//4
        # These dimensions are fixed by the layer specification. Reading a
        # Parameter.shape here leaves a Python metadata node in nnScaler's
        # native cost graph, even though no tensor computation is required.
        dim={'attention__compress__':self.c['head_dim'],
             'attention__indexer__compress__':self.c['index_dim']}[prefix]
        token=torch.arange(n,device=x.device)
        candidates=torch.where((position+1)%4==0,token,n+8)
        ends=-torch.topk(-candidates,capacity,dim=-1,sorted=True)[0]
        projected=(x@self.p[prefix+'kv'].to(x.dtype)).reshape(n,2,dim)
        logits=(x@self.p[prefix+'gate'].to(x.dtype)).reshape(n,2,dim)
        logits=logits+self.p[prefix+'bias'][position%4].reshape(n,2,dim)
        branches=torch.arange(2,device=x.device)
        indices=ends[:,None,None]-(branches[None,:,None]+1)*4+1+torch.arange(4,device=x.device)[None,None]
        valid=(ends[:,None]<n)&(position[ends.clamp(max=n-1),None]>=(branches[None]+1)*4-1)
        indices=indices.clamp(0,n-1)
        values=projected.float()[indices,branches[None,:,None]]
        z=logits[indices,branches[None,:,None]]
        active=valid.any(1)
        z=torch.where(active[:,None,None,None],z.masked_fill(~valid[:,:,None,None],-torch.inf),0.)
        values=torch.where(valid[:,:,None,None],values,0.)
        probability=z.reshape(capacity,8,dim).softmax(1).reshape(capacity,2,4,dim)
        compressed=(probability*values).sum((1,2)).to(x.dtype)
        compressed=self.rotary(self.rms(compressed,self.p[prefix+'norm']),position[ends.clamp(max=n-1)]-3)
        return compressed,ends

    def score_domain(self,iq,ik,gates):
        pieces=[]
        if self.program=='R':
            domains=self.score_domains
        else:domains=[(0,self.tokens,0,ik.shape[0])]
        for qlo,qhi,klo,khi in domains:
            for lo in range(qlo,qhi,64):
                hi=min(lo+64,qhi)
                products=fp32_mm(iq[lo:hi].reshape((hi-lo)*iq.shape[1],iq.shape[2]),ik[klo:khi].T)
                score=(products.reshape(hi-lo,iq.shape[1],khi-klo).relu()*gates[lo:hi,:,None]).sum(1)
                pieces.append(F.pad(score,(klo,ik.shape[0]-khi),value=-torch.inf))
        return torch.cat(pieces)

    def attention_kernel(self,query,bank,indices,mask,sink):
        return indexed_attention(query,bank,indices,mask,sink)

    def attention(self,x,starts):
        c,p,n=self.c,self.p,self.tokens
        position,documents=self.coordinates(starts)
        latent=self.rms(x@p['attention__q_down'].to(x.dtype),p['attention__q_norm'])
        query=self.rotary(self.rms((latent@p['attention__q_up'].to(x.dtype)).reshape(n,c['heads'],c['head_dim']),1.),position)
        window=self.rotary(self.rms(x@p['attention__window_kv'].to(x.dtype),p['attention__window_norm']),position)
        compressed,ends=self.compress('attention__compress__',x,position)
        token=torch.arange(n,device=x.device)
        local=(token[:,None]-torch.arange(c['window'],device=x.device)[None]).clamp(0,n-1)
        local_mask=(token[:,None]>=torch.arange(c['window'],device=x.device)[None])&(documents[:,None]==documents[local])
        allowed=(ends[None]<n)&(token[:,None]>=ends[None])&(documents[:,None]==documents[ends.clamp(max=n-1)][None])
        if self.program=='N_sel':
            chosen=torch.arange(compressed.shape[0],device=x.device)[None].expand(n,compressed.shape[0])
            compact_mask=allowed
        else:
            ix,ilatent=x.detach(),latent.detach()
            ik,_=self.compress('attention__indexer__compress__',ix,position)
            iq=self.rotary((ilatent@p['attention__indexer__q_up'].to(x.dtype)).reshape(n,c['index_heads'],c['index_dim']),position)
            gates=fp32_mm(ix,p['attention__indexer__weights'].to(x.dtype))*(c['index_heads']*c['index_dim'])**-.5
            scores=self.score_domain(iq.detach(),ik.detach(),gates.detach()).masked_fill(~allowed,-torch.inf)
            chosen=torch.topk(scores,min(c['top_k'],compressed.shape[0]),dim=-1)[1]
            compact_mask=allowed.gather(1,chosen)
            selected_scores=[]
            for lo in range(0,n,64):
                hi=min(lo+64,n);keys=ik.float()[chosen[lo:hi]].to(x.dtype)
                products=fp32_bmm(iq[lo:hi],keys.transpose(1,2))
                selected_scores.append((products.relu()*gates[lo:hi,:,None]).sum(1))
            selected_scores=torch.cat(selected_scores)
        ids=torch.cat((local,chosen+n),1);mask=torch.cat((local_mask,compact_mask),1)
        out,mass=self.attention_kernel(query,torch.cat((window,compressed)),ids,mask,p['attention__sink'])
        out=self.rotary(out,position,inverse=True)
        out=torch.einsum('t g d, g d r -> t g r',out.reshape(n,c['output_groups'],-1),p['attention__out_a'].to(x.dtype)).reshape(n,-1)
        out=out@p['attention__out_b'].to(x.dtype)
        if self.program=='N_sel':return out,torch.zeros_like(out[:,0],dtype=torch.float32)
        teacher=mass[:,c['window']:];total=teacher.sum(-1,keepdim=True)
        teacher=(teacher/torch.where(total>0,total,1.)).detach()
        logits=torch.where(compact_mask.any(-1,keepdim=True),selected_scores.masked_fill(~compact_mask,-torch.inf),0.)
        log_probs=F.log_softmax(logits,dim=-1)
        kl=torch.where(compact_mask,teacher*(teacher.clamp(min=1e-30).log()-log_probs),0.).sum(-1)
        return out,kl

    def hc_pre(self,prefix,x):
        p,c=self.p,self.c;hc=c['hc_mult'];flat=x.float().reshape(self.tokens,-1)
        mixes=(flat@p[prefix+'fn'])*torch.rsqrt((flat*flat).mean(-1,keepdim=True)+c['norm_eps'])
        pre=torch.sigmoid(mixes[:,:hc]*p[prefix+'scale'][0]+p[prefix+'base'][:hc])+c['hc_eps']
        post=2*torch.sigmoid(mixes[:,hc:2*hc]*p[prefix+'scale'][1]+p[prefix+'base'][hc:2*hc])
        comb=(mixes[:,2*hc:]*p[prefix+'scale'][2]+p[prefix+'base'][2*hc:]).reshape(self.tokens,hc,hc).softmax(-1)+c['hc_eps']
        comb=comb/(comb.sum(-2,keepdim=True)+c['hc_eps'])
        for _ in range(c['hc_sinkhorn_iters']-1):
            comb=comb/(comb.sum(-1,keepdim=True)+c['hc_eps'])
            comb=comb/(comb.sum(-2,keepdim=True)+c['hc_eps'])
        return (x.float()*pre[:,:,None]).sum(-2).to(x.dtype),post,comb

    def hc_post(self,update,residual,post,comb):
        return (post[:,:,None]*update.float()[:,None]+torch.einsum('t i j, t i d -> t j d',comb,residual.float())).to(residual.dtype)

    def routed_kernel(self,x,selected,weights):
        p=self.p
        return routed_grouped_swiglu(x,selected,weights,self.expert_ids,
            p['moe__experts__gate'].to(x.dtype),p['moe__experts__up'].to(x.dtype),p['moe__experts__down'].to(x.dtype)).to(x.dtype)

    def moe(self,x,tokens):
        p,c=self.p,self.c
        scores=self.softplus(fp32_mm(x,p['moe__gate'].to(x.dtype))).sqrt()
        selected=self.hashes[tokens]
        weights=scores.gather(-1,selected);weights=weights/weights.sum(-1,keepdim=True)*c['route_scale']
        routed=self.routed_kernel(x,selected,weights)
        gate=(x@p['moe__shared__gate'].to(x.dtype)).float().clamp(max=c['swiglu_limit'])
        up=(x@p['moe__shared__up'].to(x.dtype)).float().clamp(-c['swiglu_limit'],c['swiglu_limit'])
        shared=(F.silu(gate)*up).to(x.dtype)@p['moe__shared__down'].to(x.dtype)
        return routed+shared

    def softplus(self,x):
        return F.softplus(x)

    def forward(self,x,tokens,starts):
        z,post,comb=self.hc_pre('hc_attn__',x)
        update,kl=self.attention(self.rms(z,self.p['attn_norm']),starts)
        x=self.hc_post(update,x,post,comb)
        z,post,comb=self.hc_pre('hc_ffn__',x)
        update=self.moe(self.rms(z,self.p['ffn_norm']),tokens)
        return self.hc_post(update,x,post,comb),kl
