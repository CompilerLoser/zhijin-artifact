"""Row tokens -> core -> row logits; label halo and one full-parameter SUM."""
import torch
import torch.distributed as dist
from torch.nn import functional as F
from models.dsk_row import reduce_gradients,transfer_stats
from cfp.runtime.transport import fetch

def forward(model,tokens,lengths,plan,group=None,target_denominator=None,token_denominator=None):
    plans=[plan]*len(model.layers) if not isinstance(plan,(list,tuple)) else list(plan)
    assert len(plans)==len(model.layers)
    for ratio,core,p in zip(model.ratios,model.layers,plans):
        assert p.world==dist.get_world_size(group)
        assert p.query=='row' or (group is None and ratio==4 and p.query=='replicated' and getattr(core,'compression_backend','source')=='projected'), 'replicated LM supports only default-world projected CSA'

    n=sum(lengths);assert n<=model.max_tokens
    world=dist.get_world_size(group);rank=dist.get_rank(group);block=(n+world-1)//world;lo=rank*block
    ids=torch.arange(lo,lo+len(tokens),device=tokens.device)
    ends=torch.tensor(lengths,device=tokens.device).cumsum(0)-1
    valid=~torch.isin(ids,ends);target_ids=ids[valid]+1
    # Only requested next-token labels, never all-token replication. Exact FP32
    # transport for integer IDs < 2**24; labels have no differentiable adjoint.
    labels,lr=fetch(tokens[:,None].float(),target_ids,n,group=group)
    embedded=model.embed(tokens);y=embedded;stages=[];kl_total=None
    for core,layer_plan in zip(model.layers,plans):
        x=y.detach().requires_grad_(True);core.gradient_mode='none'
        y,kl=core.execute(x,tokens,lengths,layer_plan,group=group)
        stages.append(dict(input=x,output=y,kl=kl,core=core))
        kl_total=kl if kl_total is None else kl_total+kl
    target_denominator=n-len(lengths) if target_denominator is None else target_denominator
    token_denominator=n if token_denominator is None else token_denominator
    assert target_denominator>0 and token_denominator>0
    logits=model.logits(y)
    ce=F.cross_entropy(logits[valid],labels[:,0].long(),reduction='sum')/target_denominator
    loss=ce+kl_total.sum()/token_denominator
    return dict(logits=logits,kl=kl_total,loss=loss,ce=ce,embedded=embedded,input=stages[0]['input'],stages=stages,
                labels=transfer_stats(lr,1,False),lengths=lengths,group=group,token_denominator=token_denominator,target_denominator=target_denominator)

def backward(model,record):
    # Each core keeps its own communication invocation/record. No autograd edge
    # crosses the detached layer boundary: complete its explicit paired VJP,
    # then inject the finished input adjoint into the previous layer exactly once.
    stages=record['stages'];n=record.get('token_denominator',sum(record['lengths']));downstream=None;order=[]
    for i in reversed(range(len(stages))):
        stage=stages[i]
        objective=record['ce'] if downstream is None else (stage['output']*downstream.detach()).sum()
        stage['core'].execute_backward(objective+stage['kl'].sum()/n)
        downstream=stage['input'].grad;order.append(i)
        core=stage['core']
        if core.layer_plan.query=='replicated':
            assert core.replica_record is None and not core.invocations
        else:assert core.row_record is None
    record['embedded'].backward(downstream)
    reduce_gradients(model.parameters(),'bucket',group=record.get('group'))
    return dict(cores=[s['core'].communication for s in stages],labels=record['labels'],reverse_layer_order=order,
                boundary_input_grad_norms=[s['input'].grad.norm().item() for s in stages],
                paired_records_remaining=0,total_parameter_SUM_calls=1,total_parameter_SUM_payload_bytes=sum(p.numel()*4 for p in model.parameters()))
