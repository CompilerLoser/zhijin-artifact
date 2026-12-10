"""Contiguous external row shards; communication boundaries have explicit VJPs."""
from dataclasses import dataclass
from types import SimpleNamespace
import torch
import torch.distributed as dist
from models.dsk_layer import DistributedLayer,LayerCompressor
from models.dsk_compress import metadata
from cfp.runtime.executor import ExecutionPlan,forward as compress_forward
from cfp.runtime.transport import fetch,fetch_backward,gather_backward,gather_output,owner,LocalTransferRecord
from deepseek_torch import fp32_mm,fp32_bmm
from torch.nn import functional as F

def transfer_stats(record,width,reverse=True):
    incoming=sum(record.send_counts);outgoing=sum(record.recv_counts)
    return dict(incoming_value_rows=incoming,outgoing_value_rows=outgoing,row_width=width,
        request_ids_sent=incoming,request_ids_received=outgoing,count_vector_elements=len(record.send_counts),
        forward_values_tx_rx_bytes=(incoming+outgoing)*width*record.value_element_size,
        reverse_values_tx_rx_bytes=(incoming+outgoing)*width*4 if reverse else 0)

def compression_stats(record,world):
    m,d=record.flat.shape;k=len(record.row_ids)
    return dict(local_outputs=k,valid_outputs=m,dim=d,forward_KV_tx_bytes=k*(world-1)*d*record.flat.element_size(),
        forward_KV_rx_bytes=(m-k)*d*record.flat.element_size(),reverse_full_flat_allreduce_elements=m*d,
        source=transfer_stats(record.transfer,record.values.shape[1]) if hasattr(record.transfer,'send_counts') else dict(protocol='local replicated read',unique_rows=len(record.transfer.unique_ids)))

@dataclass(frozen=True)
class LayerPlan:
    query: str
    attention_compression: str
    indexer_compression: str
    world: int

def reduce_gradients(parameters, mode='bucket',group=None):
    """One FP32 SUM after all explicit adjoints; no averaging."""
    params=list(parameters)
    if mode=='none':return
    for p in params:
        if p.grad is None:p.grad=torch.zeros_like(p)
    if mode=='individual':
        for p in params:
            p.grad=p.grad.contiguous();dist.all_reduce(p.grad,group=group)
    elif mode=='bucket':
        assert all(p.grad.dtype==torch.float32 for p in params)
        bucket=torch.cat([p.grad.reshape(-1) for p in params]);dist.all_reduce(bucket,group=group)
        offset=0
        for p in params:
            p.grad=bucket[offset:offset+p.numel()].view_as(p);offset+=p.numel()
    else:raise ValueError(mode)


def hc_pre_math(x,fn,scale,base,norm_eps,hc_eps,iters):
    hc=x.shape[1];flat=x.float().flatten(1)
    mixes=(flat@fn)*torch.rsqrt((flat*flat).mean(-1,keepdim=True)+norm_eps)
    pre=torch.sigmoid(mixes[:,:hc]*scale[0]+base[:hc])+hc_eps
    post=2*torch.sigmoid(mixes[:,hc:2*hc]*scale[1]+base[hc:2*hc])
    comb=(mixes[:,2*hc:]*scale[2]+base[2*hc:]).reshape(-1,hc,hc).softmax(-1)+hc_eps
    comb=comb/(comb.sum(-2,keepdim=True)+hc_eps)
    for _ in range(iters-1):
        comb=comb/(comb.sum(-1,keepdim=True)+hc_eps)
        comb=comb/(comb.sum(-2,keepdim=True)+hc_eps)
    return (x.float()*pre[:,:,None]).sum(-2).to(x.dtype),post,comb


def hc_post_math(update,residual,post,comb):
    return (post[:,:,None]*update.float()[:,None]+torch.einsum('t i j,t i d->t j d',comb,residual.float())).to(residual.dtype)


class RowLayer(DistributedLayer):
    def configure_local(self, compile_math=False, gradient_mode='individual'):
        if compile_math:
            # The explicit multi-stage VJP retains the graph. AOT's donated
            # backward buffers must not be consumed on its first traversal.
            import torch._functorch.config as aot_config
            aot_config.donated_buffer=False
        self.gradient_mode=gradient_mode
        self.local_pre=torch.compile(hc_pre_math,fullgraph=True,dynamic=True) if compile_math else hc_pre_math
        self.local_post=torch.compile(hc_post_math,fullgraph=True,dynamic=True) if compile_math else hc_post_math
        return self

    def configure_compression(self,backend='source'):
        assert backend in ('source','projected')
        self.compression_backend=backend
        return self

    def hc_pre(self,prefix,x):
        if not hasattr(self,'local_pre'):return super().hc_pre(prefix,x)
        p,c=self.p,self.c
        return self.local_pre(x,p[prefix+'fn'],p[prefix+'scale'],p[prefix+'base'],c['norm_eps'],c['hc_eps'],c['hc_sinkhorn_iters'])

    def hc_post(self,update,residual,post,comb):
        if not hasattr(self,'local_post'):return super().hc_post(update,residual,post,comb)
        return self.local_post(update,residual,post,comb)

    def compress(self,prefix,x,position):
        # In replicated-query mode each rank already owns all normalized source
        # rows. Only output rows are partitioned; source reads are strictly local.
        plan=self.layer_plan
        organization=plan.attention_compression if prefix=='attention__compress__' else plan.indexer_compression
        dim=self.c['head_dim'] if prefix=='attention__compress__' else self.c['index_dim']
        adapter=LayerCompressor(self,prefix,dim)
        if getattr(self,'compression_backend','source')=='projected':
            from cfp.runtime.dsk_projected_replicated import forward
            record=forward(adapter,x,self.lengths,organization)
            self.invocations.append((record,adapter,x,0,len(x),prefix))
            return record.flat,record.ends
        pos,ends,ids,mask=metadata(self.lengths,x.device)
        rows=torch.arange(len(ends),device=x.device)
        assignment=owner(ends,len(x),plan.world) if organization=='grouped' else owner(rows,len(ends),plan.world)
        row_ids=rows[assignment==dist.get_rank()];ids=ids[row_ids];mask=mask[row_ids]
        unique=torch.unique(ids[mask],sorted=True)
        inverse=torch.zeros_like(ids);inverse[mask]=torch.searchsorted(unique,ids[mask])
        values=x.detach()[unique].requires_grad_(True)
        output=adapter(values,inverse,mask,pos[ends[row_ids]])
        flat=gather_output(output,row_ids,len(ends)).detach().requires_grad_(True)
        record=SimpleNamespace(flat=flat,row_ids=row_ids,values=values,output=output,transfer=LocalTransferRecord(unique,len(x)))
        self.invocations.append((record,adapter,x,0,len(x),prefix))
        return flat,ends

    def row_forward(self,x,tokens,lengths,plan,group=None):
        self.process_group=group
        self.bind_lengths(lengths);self.layer_plan=plan
        n=sum(lengths);local=len(x);rank=dist.get_rank(group);block=(n+plan.world-1)//plan.world
        lo=rank*block;global_ids=torch.arange(lo,lo+local,device=x.device)
        relation=metadata(lengths,x.device);pos,ends,_,_=relation
        docs=torch.repeat_interleave(torch.arange(len(lengths),device=x.device),torch.tensor(lengths,device=x.device))
        self.tokens=local
        self.audit_query_ids=global_ids
        z,post,comb=self.hc_pre('hc_attn__',x)
        a=self.rms(z,self.p['attn_norm']);leaf=a.detach().requires_grad_(True)
        c,p=self.c,self.p
        latent=self.rms(leaf@p['attention__q_down'].to(leaf.dtype),p['attention__q_norm'])
        query=self.rotary(self.rms((latent@p['attention__q_up'].to(leaf.dtype)).reshape(local,c['heads'],c['head_dim']),1.),pos[global_ids])
        window=self.rotary(self.rms(leaf@p['attention__window_kv'].to(leaf.dtype),p['attention__window_norm']),pos[global_ids])
        raw_ids=(global_ids[:,None]-torch.arange(c['window'],device=x.device)[None]).clamp(0,n-1)
        raw_mask=(global_ids[:,None]>=torch.arange(c['window'],device=x.device)[None])&(docs[global_ids,None]==docs[raw_ids])
        needed=torch.unique(raw_ids[raw_mask],sorted=True)
        window_values,wr=fetch(window.detach(),needed,n,group=group)
        window_ids=torch.zeros_like(raw_ids);window_ids[raw_mask]=torch.searchsorted(needed,raw_ids[raw_mask])
        records=[]
        for prefix,dim,organization in [('attention__compress__',c['head_dim'],plan.attention_compression),('attention__indexer__compress__',c['index_dim'],plan.indexer_compression)]:
            adapter=LayerCompressor(self,prefix,dim)
            if getattr(self,'compression_backend','source')=='projected':
                from cfp.runtime.dsk_projected import forward as projected_forward
                rec=projected_forward(adapter,leaf.detach(),lengths,organization,group=group,relation=relation)
            else:
                assert organization in ('flat','grouped'), 'Feature requires projected backend'
                rec=compress_forward(ExecutionPlan(organization,plan.world),adapter,leaf.detach(),lengths,len(records),group=group)
            records.append((rec,adapter))
        compressed=records[0][0].flat;ik=records[1][0].flat
        allowed=(global_ids[:,None]>=ends[None])&(docs[global_ids,None]==docs[ends][None])
        iq=self.rotary((latent.detach()@p['attention__indexer__q_up'].to(leaf.dtype)).reshape(local,c['index_heads'],c['index_dim']),pos[global_ids])
        gates=fp32_mm(leaf.detach(),p['attention__indexer__weights'].to(leaf.dtype))*(c['index_heads']*c['index_dim'])**-.5
        scores=self.score_domain(iq.detach(),ik.detach(),gates.detach()).masked_fill(~allowed,-torch.inf)
        chosen=torch.topk(scores,min(c['top_k'],len(ends)),dim=-1)[1]
        compact_mask=allowed.gather(-1,chosen)
        selected_scores=[]
        for start in range(0,local,64):
            end=min(start+64,local);keys=ik.float()[chosen[start:end]].to(leaf.dtype)
            products=fp32_bmm(iq[start:end],keys.transpose(1,2))
            selected_scores.append((products.relu()*gates[start:end,:,None]).sum(1))
        selected_scores=torch.cat(selected_scores)
        bank=torch.cat((window_values,compressed))
        indices=torch.cat((window_ids,chosen+len(window_values)),1)
        mask=torch.cat((raw_mask,compact_mask),1)
        attended,mass=self.attention_kernel(query,bank,indices,mask,p['attention__sink'])
        attended=self.rotary(attended,pos[global_ids],inverse=True)
        attended=torch.einsum('t g d,g d r->t g r',attended.reshape(local,c['output_groups'],-1),p['attention__out_a'].to(leaf.dtype)).reshape(local,-1)@p['attention__out_b'].to(leaf.dtype)
        teacher=mass[:,c['window']:];total=teacher.sum(-1,keepdim=True)
        teacher=(teacher/torch.where(total>0,total,1.)).detach()
        logits=torch.where(compact_mask.any(-1,keepdim=True),selected_scores.masked_fill(~compact_mask,-torch.inf),0.)
        log_probs=F.log_softmax(logits,dim=-1)
        kl=torch.where(compact_mask,teacher*(teacher.clamp(min=1e-30).log()-log_probs),0.).sum(-1)
        residual=self.hc_post(attended,x,post,comb)
        z,post,comb=self.hc_pre('hc_ffn__',residual)
        update=self.moe(self.rms(z,p['ffn_norm']),tokens)
        output=self.hc_post(update,residual,post,comb)
        self.communication=dict(query='row',input_rows=len(x),output_rows=len(output),
            window=transfer_stats(wr,c['head_dim']),compression=[rec.communication if hasattr(rec,'strategy') else compression_stats(rec,plan.world) for rec,_ in records],
            parameter_allreduce_elements=sum(p.numel() for p in self.parameters()),parameter_allreduce_tensors=len(list(self.parameters())))
        self.row_record=(a,leaf,window,window_values,wr,records)
        return output,kl

    def row_backward(self,loss):
        group=getattr(self,"process_group",None)
        a,leaf,window,window_values,wr,records=self.row_record
        loss.backward(retain_graph=True)
        compression_dx=None
        for i in reversed(range(2)):
            rec,adapter=records[i]
            if hasattr(rec,'strategy'):
                from cfp.runtime.dsk_projected import backward as projected_backward
                dx=projected_backward(rec)
                if i==0:compression_dx=dx
                continue
            dy=gather_backward(rec.flat.grad if rec.flat.grad is not None else torch.zeros_like(rec.flat),rec.row_ids,group=group)
            grads=torch.autograd.grad(rec.output,(rec.values,*adapter.parameters()),dy.to(rec.output.dtype))
            dx=fetch_backward(grads[0],rec.transfer)
            for p,g in zip(adapter.parameters(),grads[1:]):
                if p.grad is None:p.grad=g.contiguous()
                else:p.grad.add_(g)
            if i==0:compression_dx=dx  # indexer source is detached in original model
        dw=fetch_backward(window_values.grad,wr)
        torch.autograd.backward(window,dw.to(window.dtype))
        torch.autograd.backward(a,(leaf.grad.float()+compression_dx).to(a.dtype))
        mode=getattr(self,'gradient_mode','individual')
        reduce_gradients(self.parameters(),mode,group=group)
        self.communication['parameter_allreduce_calls']=0 if mode=='none' else (1 if mode=='bucket' else len(list(self.parameters())))
        if mode=='none':
            self.communication['parameter_allreduce_elements']=0
            self.communication['parameter_allreduce_tensors']=0
        self.row_record=None

    def execute(self,x,tokens,lengths,plan,group=None):
        if plan.query=='row':return self.row_forward(x,tokens,lengths,plan,group=group)
        assert group is None, 'Stage-group execution currently supports row plans only'
        self.bind_lengths(lengths);self.layer_plan=plan
        self.audit_query_ids=None
        n=sum(lengths);rank=dist.get_rank();block=(n+plan.world-1)//plan.world;lo=rank*block
        full,tr=fetch(x.detach().flatten(1),torch.arange(n,device=x.device),n)
        full=full.reshape(n,self.c['hc_mult'],self.c['width']);full.retain_grad()
        # Token IDs are metadata, transmitted explicitly for replicated MoE routing.
        token_values,token_tr=fetch(tokens[:,None].float(),torch.arange(n,device=x.device),n)
        global_tokens=token_values[:,0].long()
        starts=torch.zeros(n,device=x.device,dtype=torch.bool)
        starts[torch.tensor([0]+list(torch.tensor(lengths).cumsum(0).tolist())[:-1],device=x.device)]=True
        self.set_plan(ExecutionPlan(plan.attention_compression,plan.world))
        self.plans={'attention__compress__':ExecutionPlan(plan.attention_compression,plan.world),'attention__indexer__compress__':ExecutionPlan(plan.indexer_compression,plan.world)}
        y,kl=super().forward(full,global_tokens,starts)
        self.communication=dict(query='replicated',input_rows=len(x),output_rows=len(x),
            entry=transfer_stats(tr,self.c['hc_mult']*self.c['width']),tokens=transfer_stats(token_tr,1,False),
            compression=[rec.communication if hasattr(rec,'strategy') else compression_stats(rec,plan.world) for rec,*_ in self.invocations],
            parameter_allreduce_elements=sum(p.numel() for p in self.parameters()),parameter_allreduce_tensors=len(list(self.parameters())))
        self.replica_record=(full,tr,x)
        return y[lo:lo+len(x)],kl[lo:lo+len(x)]

    def execute_backward(self,loss):
        if self.layer_plan.query=='row':self.row_backward(loss);return
        full,tr,x=self.replica_record
        if getattr(self,'compression_backend','source')=='projected':
            from cfp.runtime.dsk_projected_replicated import backward
            loss.backward(retain_graph=True)
            for rec,adapter,source,lo,hi,prefix in reversed(self.invocations):
                dx=backward(rec)
                if source.requires_grad:torch.autograd.backward(source,dx.to(source.dtype))
            mode=getattr(self,'gradient_mode','individual')
            reduce_gradients(self.parameters(),mode)
            self.communication['parameter_allreduce_calls']=0 if mode=='none' else (1 if mode=='bucket' else len(list(self.parameters())))
            self.invocations.clear()
        else:self.paired_backward(loss,full,reduce_input=False)
        x.grad=fetch_backward(full.grad.flatten(1),tr).reshape_as(x).to(x.dtype)
        self.replica_record=None
