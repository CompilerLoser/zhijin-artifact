"""Strong MANUAL whole-document oracle, not outer-layout automatic planning."""
import torch
import torch.distributed as dist
from torch.nn import functional as F
from cfp.runtime.transport import fetch,fetch_indexed,indexed_backward,owner
from models.hnet_distributed import stats
from models.hnet_training import sum_gradient_bucket

def execute_document(model,local_tokens,lengths,invocation=0):
    n=sum(lengths);world=dist.get_world_size();rank=dist.get_rank();block=(n+world-1)//world;lo=rank*block
    device=local_tokens.device
    docs=torch.repeat_interleave(torch.arange(len(lengths),device=device),torch.tensor(lengths,device=device))
    owner_map=owner(docs,len(lengths),world)
    all_ids=torch.arange(n,device=device);source_ids=all_ids[owner_map==rank]
    own_docs=[d for d in range(len(lengths)) if int(owner(torch.tensor(d),len(lengths),world))==rank]
    own_lengths=[lengths[d] for d in own_docs]
    raw,tr=fetch(local_tokens[:,None].float(),source_ids,n)
    if own_docs:
        encoded=model.encoder(model.embedding(raw[:,0].long()),own_lengths)
        core=model.core(encoded,own_lengths)
        hidden=model.decoder(core['output'],own_lengths)
        selected=core['boundary_mask'].sum().detach().float();prob_sum=core['boundary_prob'][:,1].sum()
        counts=core['selected_counts']
    else:
        hidden=torch.empty((0,16),device=device,requires_grad=True)
        selected=torch.zeros((),device=device);prob_sum=torch.zeros((),device=device,requires_grad=True);counts=[]
    dist.all_reduce(selected);f=selected/n;ratio=model.core.target_ratio
    aux=((1-f)/world+(ratio*f-1)*prob_sum/n)*ratio/(ratio-1)
    row_ids=torch.arange(lo,lo+len(local_tokens),device=device)
    values,rr=fetch_indexed(hidden.detach(),source_ids,row_ids,owner_map)
    logits=model.head(values)
    # Next byte only; fetch one successor ID across each row boundary. Document
    # last positions are masked, so no next-document target enters the loss.
    next_ids=(row_ids+1).clamp(max=n-1)
    target,tt=fetch(local_tokens[:,None].float(),next_ids,n)
    ends=torch.tensor(lengths,device=device).cumsum(0)-1
    valid=~(row_ids[:,None]==ends[None]).any(1)
    ce=F.cross_entropy(logits[valid],target[:,0].long()[valid],reduction='sum')/(n-len(lengths))
    model.document_record=(hidden,values,rr,ce,aux)
    model.communication=dict(path='manual whole-document owner encoder/core/decoder; row LM head',invocation=invocation,
        own_documents=own_docs,local_selected_counts=counts,token_supply=stats(tr),output_restore=stats(rr),target_successor=stats(tt),
        payloads=dict(token_supply_width=1,token_supply_dtype='FP32 byte IDs',output_restore_width=16,output_dtype='FP32',target_width=1),
        total_selected=int(selected),scope='manual oracle; not a choice in core-only planner')
    return dict(logits=logits,loss=ce+.01*aux,ce=ce,aux_loss=aux)

def document_backward(model):
    hidden,values,rr,ce,aux=model.document_record
    ce.backward()
    dh=indexed_backward(values.grad,rr)
    ((hidden*dh).sum()+.01*aux).backward()
    model.communication['parameter_bucket']=sum_gradient_bucket(model.parameters())
    model.document_record=None
