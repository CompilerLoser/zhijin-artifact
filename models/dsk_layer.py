"""Complete research decoder around distributed compression boundaries.
This base provides serial math and the replicated-query boundary implementation.
The contiguous row-query path is in dsk_row.py.
Reuse frozen local DSK reference math including indexer KL and hash-routed MoE.
"""
import sys
from pathlib import Path
import torch
import torch.distributed as dist
VENDOR=Path(__file__).resolve().parents[1]/'vendor'/'dsk'
if str(VENDOR) not in sys.path:sys.path.insert(0,str(VENDOR))
from deepseek_torch import DeepSeekCSALayer,fp32_bmm
from deepseek_grouped_mlp import routed_loop_reference
from models.dsk_compress import Compressor
from cfp.runtime.executor import forward as compress_forward
from cfp.runtime.transport import gather_backward,fetch_backward

class ReferenceLayer(DeepSeekCSALayer):
    def compress(self,prefix,x,position):
        y,ends=super().compress(prefix,x,position)
        # Preserve the BF16 forward value, but accumulate repeated consumer
        # adjoints in FP32 before the single cast at the compressor boundary.
        return (y.float() if self.c.get('kv_accumulation')=='float32' else y),ends

    def attention_kernel(self,query,bank,indices,mask,sink):
        if self.c.get('kv_accumulation')!='float32':
            return super().attention_kernel(query,bank,indices,mask,sink)
        outputs=[];masses=[];heads,dim=query.shape[1:]
        bank32=bank.float()
        for lo in range(0,len(query),64):
            hi=min(lo+64,len(query));values=bank32[indices[lo:hi]].to(query.dtype)
            scores=fp32_bmm(query[lo:hi],values.transpose(1,2))
            logits=(scores*dim**-.5).masked_fill(~mask[lo:hi,None],-torch.inf)
            probabilities=torch.cat((logits,sink[None,:,None].expand(hi-lo,heads,1)),dim=-1).softmax(-1)[...,:-1]
            outputs.append(torch.bmm(probabilities.to(values.dtype),values));masses.append(probabilities.sum(1))
        return torch.cat(outputs),torch.cat(masses)

    def bind_lengths(self,lengths):
        self.lengths=tuple(lengths);self.tokens=sum(lengths)
        q=k=0;domains=[]
        for length in lengths:
            domains.append((q,q+length,k,k+length//4));q+=length;k+=length//4
        self.score_domains=tuple(domains)

    def score_domain(self,iq,ik,gates):
        scores=super().score_domain(iq,ik.to(iq.dtype),gates)
        if getattr(self,'audit_routes',False):
            from models.dsk_compress import metadata
            n=sum(self.lengths);pos,valid_ends,_,_=metadata(self.lengths,scores.device)
            ends=torch.full((scores.shape[1],),n+8,device=scores.device,dtype=torch.long);ends[:len(valid_ends)]=valid_ends
            docs=torch.repeat_interleave(torch.arange(len(self.lengths),device=scores.device),torch.tensor(self.lengths,device=scores.device))
            queries=getattr(self,'audit_query_ids',None)
            if queries is None:queries=torch.arange(n,device=scores.device)
            allowed=(ends[None]<n)&(queries[:,None]>=ends[None])&(docs[queries,None]==docs[ends.clamp(max=n-1)][None])
            chosen=torch.topk(scores.masked_fill(~allowed,-torch.inf),min(self.c['top_k'],scores.shape[1]),dim=-1)[1]
            self.topk_ids=torch.where(allowed.gather(1,chosen),ends[chosen],-1).detach()
        return scores

    def routed_kernel(self,x,selected,weights):
        p=self.p
        if getattr(self,'audit_routes',False):self.route_ids=selected.detach().clone()
        return routed_loop_reference(x,selected,weights,self.expert_ids,
            p['moe__experts__gate'].to(x.dtype),p['moe__experts__up'].to(x.dtype),
            p['moe__experts__down'].to(x.dtype),self.c['swiglu_limit']).to(x.dtype)

class LayerCompressor(Compressor):
    def __init__(self,layer,prefix,dim):
        torch.nn.Module.__init__(self)
        object.__setattr__(self,'layer',layer)
        self.dim=dim
        self.kv=layer.p[prefix+'kv'];self.gate=layer.p[prefix+'gate']
        self.bias_parameter=layer.p[prefix+'bias'];self.norm=layer.p[prefix+'norm']

    @property
    def bias(self):return self.bias_parameter.reshape(4,2,self.dim)

    def finish(self,value,end_pos):
        result=self.layer.rotary(self.layer.rms(value,self.norm),end_pos-3)
        return result.float() if self.layer.c.get('kv_accumulation')=='float32' else result

class DistributedLayer(ReferenceLayer):
    def set_plan(self,plan):self.plan=plan;self.invocations=[]

    def compress(self,prefix,x,position):
        dim=self.c['head_dim'] if prefix=='attention__compress__' else self.c['index_dim']
        adapter=LayerCompressor(self,prefix,dim)
        n=len(x);world=dist.get_world_size();block=(n+world-1)//world
        lo=dist.get_rank()*block;hi=min(n,lo+block)
        rec=compress_forward(getattr(self,"plans",{}).get(prefix,self.plan),adapter,x.detach()[lo:hi].contiguous(),self.lengths,len(self.invocations))
        self.invocations.append((rec,adapter,x,lo,hi,prefix))
        ends=torch.where((position+1)%4==0)[0]
        return rec.flat,ends

    def paired_backward(self,loss,input_tensor,reduce_input=True):
        # Local decoder derivative stops at compression output leaves.
        loss.backward(retain_graph=True)
        for rec,adapter,x,lo,hi,prefix in reversed(self.invocations):
            grad=rec.flat.grad if rec.flat.grad is not None else torch.zeros_like(rec.flat)
            dy=gather_backward(grad,rec.row_ids)
            grads=torch.autograd.grad(rec.output,(rec.values,*adapter.parameters()),dy.to(rec.output.dtype))
            dx=fetch_backward(grads[0],rec.transfer)
            for p,g in zip(adapter.parameters(),grads[1:]):
                if p.grad is None:p.grad=g.contiguous()
                else:p.grad.add_(g)
            if x.requires_grad:
                full=torch.zeros_like(x);full[lo:hi]=dx.to(full.dtype)
                torch.autograd.backward(x,full)
        # Replicated local loss is divided by world; compression-owner contributions
        # are unique. One final sum for every persistent parameter combines both.
        for p in self.parameters():
            if p.grad is None:p.grad=torch.zeros_like(p)
            p.grad=p.grad.contiguous();dist.all_reduce(p.grad)
        if reduce_input:dist.all_reduce(input_tensor.grad)
        self.invocations.clear()
