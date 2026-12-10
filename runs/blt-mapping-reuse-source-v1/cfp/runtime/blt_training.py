"""Complete tiny BLT correctness path: replicated ordinary blocks, row cross ops.
Explicit communication; one final parameter reduction; no performance claim.
"""
import torch
import torch.distributed as dist
from torch import nn
from torch.nn import functional as F
from cfp.runtime.blt import Plan,row_ids,forward,backward
from cfp.runtime.transport import gather_output,gather_backward
from models.blt_distributed import BLTCross,metadata


def cross_view(model,side):
    view=BLTCross.__new__(BLTCross);nn.Module.__init__(view);view.side=side
    view.cross=model.encoder_cross if side=='encoder' else model.decoder_cross
    if side=='encoder':view.pool_projection=model.pool_projection
    return view


def replicated_tokens(local,n):
    world=dist.get_world_size();block=(n+world-1)//world
    padded=torch.zeros(block,dtype=torch.long,device=local.device);padded[:len(local)]=local
    result=[torch.empty_like(padded) for _ in range(world)];dist.all_gather(result,padded)
    return torch.cat(result)[:n]


def split_apply(x,lengths,fn):return torch.cat([fn(d) for d in x.split(lengths)])


def train_step(model,optimizer,local_tokens,lengths,patches,organizations=('grouped','grouped')):
    """Run forward/loss/backward and optimizer. Returns pre-update local logits.
    Inputs tokens and output logits are ceil-contiguous row shards. Same model
    parameters as BLTCore; caller supplies fixed choices and per-batch metadata.
    """
    n=sum(lengths);pcount=sum(map(len,patches));device=local_tokens.device
    world=dist.get_world_size();ids=row_ids(n,device);pids=row_ids(pcount,device)
    tokens=replicated_tokens(local_tokens,n);optimizer.zero_grad(set_to_none=True)
    embedded=model.embedding(tokens)
    h=split_apply(embedded,lengths,lambda x:model.encoder(x,model.local_window))
    encoder=cross_view(model,'encoder');decoder=cross_view(model,'decoder')
    em=metadata(lengths,patches,'encoder',model.encoder_window,device)
    er=forward(Plan(organizations[0],'encoder',model.encoder_window),encoder,h.detach()[ids],None,em)
    pooled=gather_output(er['flat'],pids,pcount).detach().requires_grad_(True)
    latent=split_apply(pooled,list(map(len,patches)),model.global_block)
    dm=metadata(lengths,patches,'decoder',model.decoder_window,device)
    dr=forward(Plan(organizations[1],'decoder',model.decoder_window),decoder,latent.detach()[pids],h.detach()[ids],dm)
    decoder_input=gather_output(dr['flat'],ids,n).detach().requires_grad_(True)
    logits=split_apply(decoder_input,lengths,lambda x:model.output(model.final_norm(model.decoder(x,model.local_window)))).float()
    valid=torch.ones(n,dtype=torch.bool,device=device);valid[torch.tensor(lengths,device=device).cumsum(0)-1]=False
    active=ids[valid[ids]]
    local_loss=F.cross_entropy(logits[active],tokens[active+1],reduction='sum')/(n-len(lengths)) if len(active) else logits.sum()*0
    global_loss=local_loss.detach().clone();dist.all_reduce(global_loss)
    # Decoder ordinary block owns disjoint output-loss rows; its input adjoints
    # combine via the reverse of the replicated ordinary-block gather.
    dparams=[*model.decoder.parameters(),*model.final_norm.parameters(),*model.output.parameters()]
    grads=torch.autograd.grad(local_loss,[decoder_input,*dparams])
    for p,g in zip(dparams,grads[1:]):p.grad=g
    dcross=gather_backward(grads[0],ids)
    dlatent,dquery=backward(dr,decoder,dcross,reduce_parameters=False)
    sparse=torch.zeros_like(latent);sparse[pids]=dlatent
    gparams=list(model.global_block.parameters())
    grads=torch.autograd.grad(latent,[pooled,*gparams],sparse)
    for p,g in zip(gparams,grads[1:]):p.grad=g
    dpool=gather_backward(grads[0],pids)
    dsource,_=backward(er,encoder,dpool,reduce_parameters=False)
    # The TWO uses of shared encoder hidden join BEFORE exactly one encoder VJP.
    dh=dsource+dquery;sparse_h=torch.zeros_like(h);sparse_h[ids]=dh
    eparams=list(model.encoder.parameters())
    grads=torch.autograd.grad(h,[embedded,*eparams],sparse_h)
    for p,g in zip(eparams,grads[1:]):p.grad=g
    model.embedding.weight.grad=torch.autograd.grad(embedded,model.embedding.weight,grads[0])[0]
    # Every parameter (including both cross ops) is reduced once here, in order.
    for p in model.parameters():p.grad=p.grad.contiguous();dist.all_reduce(p.grad)
    stats=dict(encoder_cross=er['stats'],decoder_cross=dr['stats'],
        ordinary=dict(tokens_all_gather_padded_rows_per_rank=(n+world-1)//world,
            tokens_dtype_bytes=8,patch_activation_gather_rows_sent_per_peer=len(pids),
            decoder_activation_gather_rows_sent_per_peer=len(ids),activation_width=h.shape[1],activation_element_bytes=h.element_size(),
            patch_gather_reverse_allreduce_elements=pooled.numel(),decoder_gather_reverse_allreduce_elements=decoder_input.numel(),
            gather_protocol='transport.gather_output: all_gather counts, all_to_all IDs, all_to_all rows; includes self',
            encoder_hidden='computed fully on each rank from explicitly all-gathered tokens; only owned row slices supplied to cross ops; already available replicas deliberately not reused',
            global_block='replicated after patch-row gather',decoder_block='replicated after byte-row gather'),
        parameter_allreduce_elements=sum(p.numel() for p in model.parameters()),parameter_allreduce_calls=len(list(model.parameters())),loss_allreduce_elements=1)
    # Caller captures/checks gradients before stepping, to avoid extra copies.
    return dict(logits=logits.detach()[ids],loss=global_loss,encoder_hidden_grad=dh,stats=stats)
