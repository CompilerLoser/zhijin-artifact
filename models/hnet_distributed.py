"""H-Net dynamic core with row->row interfaces and fixed paired communication."""
from dataclasses import dataclass
import torch
import torch.distributed as dist
from torch.nn import functional as F
from models.hnet_reference import HNetCore,ema_scan,StraightThroughOne
from cfp.runtime.transport import fetch,fetch_backward,fetch_indexed,indexed_backward,gather_output,owner
from cfp.hnet_analysis import derive

@dataclass(frozen=True)
class HNetPlan:
    organization:str
    world:int
    ema_organization:str=''
    grouping_key:str='document'
    kernel_identity:str=''
    def __post_init__(self):
        assert self.organization in ('replicated','grouped')
        if not self.ema_organization:object.__setattr__(self,'ema_organization',self.organization)
        assert self.ema_organization in ('replicated','grouped')
        assert self.grouping_key in derive()['grouping_keys']

@dataclass
class HNetInvocation:
    invocation:int
    x:object
    previous:object
    previous_transfer:object
    probabilities:object
    selected:object
    selected_transfer:object
    selected_p:object
    probability_transfer:object
    latent:object
    latent_transfer:object
    latent_positions:object
    ema_values:object
    ema:object
    restored_values:object
    restore_transfer:object
    counts:list
    selected_ids:object


def stats(r):
    return dict(incoming_rows=sum(r.send_counts),outgoing_rows=sum(r.recv_counts),
                request_ids_sent=sum(r.send_counts),request_ids_received=sum(r.recv_counts))

class DistributedHNet(HNetCore):
    def execute(self,x,lengths,plan,invocation=0):
        n=sum(lengths);world=dist.get_world_size();rank=dist.get_rank()
        assert world==plan.world
        assert not plan.kernel_identity or plan.kernel_identity==self.ema_kernel_identity
        block=(n+world-1)//world;lo=rank*block
        ids=torch.arange(lo,lo+len(x),device=x.device)
        starts=torch.tensor([0]+list(torch.tensor(lengths).cumsum(0).tolist())[:-1],device=x.device)
        docs=torch.repeat_interleave(torch.arange(len(lengths),device=x.device),torch.tensor(lengths,device=x.device))
        is_start=(ids[:,None]==starts[None]).any(1)
        # Sorted unique predecessor rows; rank boundaries do not reset Router.
        previous_ids=(ids-1).clamp(min=0);unique,inverse=torch.unique(previous_ids,sorted=True,return_inverse=True)
        previous,pr=fetch(x.detach(),unique,n)
        q=F.normalize(self.q_proj_layer(previous[inverse]),dim=-1)
        k=F.normalize(self.k_proj_layer(x),dim=-1)
        p=((1-(q*k).sum(-1))/2).clamp(0,1)
        p=torch.where(is_start,torch.ones_like(p),p)
        probs=torch.stack((1-p,p),-1);choice=probs.argmax(-1);mask=choice==1
        selected_probs=probs.gather(1,choice[:,None])
        # Membership only: no activation or probability is hidden in metadata.
        all_mask=gather_output(mask[:,None].float(),ids,n)[:,0].bool()
        selected_ids=torch.where(all_mask)[0];selected_docs=docs[selected_ids]
        counts=torch.bincount(selected_docs,minlength=len(lengths)).tolist()
        assert all(c>0 for c in counts)
        m=len(selected_ids);compact_ids=torch.arange(m,device=x.device)
        assignment=owner(selected_docs,len(lengths),world)
        def layout(organization):
            rows=compact_ids[assignment==rank] if organization=='grouped' else compact_ids
            documents=[d for d in range(len(lengths)) if int(owner(torch.tensor(d),len(lengths),world))==rank] if organization=='grouped' else list(range(len(lengths)))
            return rows,documents,[counts[d] for d in documents]
        latent_ids,latent_docs,latent_counts=layout(plan.organization)
        own_ids,mine_docs,own_counts=layout(plan.ema_organization)
        selected,sr=fetch(x.detach(),selected_ids[latent_ids],n)
        # Probability supply follows EMA's layout, not an unnecessary X copy.
        selected_p,qr=fetch(p.detach()[:,None],selected_ids[own_ids],n)
        latent=self.latent(selected,latent_counts) if latent_counts else selected*0
        if plan.organization=='grouped' and plan.ema_organization=='replicated':
            ema_values,lr=fetch_indexed(latent.detach(),latent_ids,own_ids,assignment)
            lp=None
        else:
            lp=torch.searchsorted(latent_ids,own_ids)
            ema_values=latent.detach()[lp].requires_grad_(True);lr=None
        scanned=self.scan(ema_values,selected_p[:,0],own_counts) if own_counts else ema_values*0+selected_p.sum()*0
        restore_ids=all_mask.long().cumsum(0)[ids]-1
        needed,restore_inverse=torch.unique(restore_ids,sorted=True,return_inverse=True)
        if plan.ema_organization=='grouped':
            restored_values,rr=fetch_indexed(scanned.detach(),own_ids,needed,assignment)
        else:
            restored_values=scanned.detach().requires_grad_(True);rr=None
            restore_inverse=restore_ids
        restored=restored_values[restore_inverse]
        residual=self.residual_proj(x)
        output=restored*StraightThroughOne.apply(selected_probs)+residual
        # Global f has no derivative. Sum local p contributions / GLOBAL token N.
        # Each rank contributes exactly its local p derivative, and 1/world of
        # the constant term; loss is summed across ranks by the paired backward.
        f=all_mask.float().sum()/n;ratio=self.target_ratio
        aux=((1-f)/world+((ratio*f)-1)*p.sum()/n)*ratio/(ratio-1)
        self.record=HNetInvocation(invocation,x,previous,pr,p,selected,sr,selected_p,qr,latent,lr,lp,ema_values,scanned,restored_values,rr,counts,selected_ids)
        self.communication=dict(invocation=invocation,organization=plan.organization,ema_organization=plan.ema_organization,counts=counts,selected_rows=m,
            owned_documents=mine_docs,owned_latent_documents=latent_docs,owned_latent_rows=len(latent_ids),owned_selected_rows=len(own_ids),latent_conversion=stats(lr) if lr else dict(protocol='local select'),router_predecessor=stats(pr),
            selected_values=stats(sr),selected_probability=stats(qr),restore=stats(rr) if rr else dict(protocol='local replicated bank'),
            forward_dtype='float32',reverse_dtype='float32',parameter_allreduce_elements=sum(p.numel() for p in self.parameters()),
            metadata_mask_rows=n,metadata_protocol='alltoall IDs and boolean-as-FP32 values',
            membership_checksum=int((selected_ids*(compact_ids+1)).sum()))
        return dict(output=output,aux_loss=aux,boundary_prob=probs,boundary_mask=mask,selected_counts=counts)

    def execute_backward(self,loss,reduce_parameters=True):
        r=self.record;loss.backward(retain_graph=True)
        dscan=indexed_backward(r.restored_values.grad,r.restore_transfer) if r.restore_transfer else r.restored_values.grad
        params=list(self.latent.parameters())
        dv,dprob=torch.autograd.grad(r.ema,(r.ema_values,r.selected_p),dscan)
        if r.latent_transfer:
            dlatent=indexed_backward(dv,r.latent_transfer)
        else:
            dlatent=torch.zeros_like(r.latent).index_add_(0,r.latent_positions,dv)
        gradients=torch.autograd.grad(r.latent,(r.selected,*params),dlatent,allow_unused=True)
        dx=fetch_backward(gradients[0],r.selected_transfer)
        dp=fetch_backward(dprob,r.probability_transfer)[:,0]
        # Add probability transport adjoint to local STE and auxiliary derivatives.
        torch.autograd.backward(r.probabilities,dp)
        dx.add_(fetch_backward(r.previous.grad,r.previous_transfer))
        r.x.grad.add_(dx)
        for p,g in zip(params,gradients[1:]):
            if g is not None:p.grad=g.contiguous() if p.grad is None else p.grad+g
        if reduce_parameters:
            from models.hnet_training import sum_gradient_bucket
            self.communication['parameter_bucket']=sum_gradient_bucket(self.parameters())
        else:
            self.communication['parameter_allreduce_elements']=0
            self.communication['parameter_bucket']=dict(calls=0,deferred_to='whole LM')
        self.record=None
