"""Row byte blocks + actual halo; row or replicated global PATCH block.
Explicit gather adjoints and a single total parameter SUM per step.
"""
import time
import torch
import torch.distributed as dist
from torch.nn import functional as F
from cfp.runtime.transport import fetch,fetch_backward,gather_output,gather_backward
from cfp.runtime.blt import Plan,row_ids,forward,backward
from cfp.runtime.blt_training import cross_view,split_apply
from models.blt_distributed import metadata
from models.blt_row import block_queries


# One shared callable for row ordinary_forward AND replicated_global; eager default.
_eager_block_queries = block_queries
_compiled_block_queries = None

def configure_local_math(compiled=False):
    global block_queries, _compiled_block_queries
    if compiled and _compiled_block_queries is None:
        _compiled_block_queries = torch.compile(_eager_block_queries, fullgraph=True, dynamic=True)
    block_queries = _compiled_block_queries if compiled else _eager_block_queries
    return 'block_queries-fullgraph-dynamic-v1' if compiled else 'eager'

def transfer_stats(record,width,backward=True):
    if record is None:return dict(remote_rows_requested=0,forward_payload_bytes=0,reverse_payload_bytes=0,request_ids_bytes=0,counts_bytes=0)
    rows=sum(record.send_counts);world=dist.get_world_size()
    return dict(remote_rows_requested=rows,forward_payload_bytes=rows*width*4,
                reverse_payload_bytes=rows*width*4 if backward else 0,
                request_ids_bytes=rows*8,counts_bytes=(world-1)*8)


def ordinary_forward(block,source,lengths,window,reuse=None):
    if reuse is not None:
        from cfp.runtime.reuse import apply_existing_transfer
        values=apply_existing_transfer(source,reuse['transfer']);meta=reuse['metadata']
        out=block_queries(block,values,meta['qindex'],meta['qpos'],meta['kpos'],meta['mask'])
        stats=transfer_stats(reuse['transfer'],source.shape[1]);stats['request_ids_bytes']=0;stats['counts_bytes']=0
        return dict(output=out,values=values,transfer=reuse['transfer'],metadata=meta,stats=stats)
    n=sum(lengths);device=source.device;ids=row_ids(n,device)
    starts=torch.tensor([0]+list(torch.tensor(lengths).cumsum(0).tolist())[:-1],device=device)
    docs=torch.repeat_interleave(torch.arange(len(lengths),device=device),torch.tensor(lengths,device=device))
    pos=torch.arange(n,device=device)-starts[docs]
    # Small correctness metadata; values are NOT replicated. Dense metadata is
    # a deliberate prototype limitation, not a high-performance halo builder.
    all_ids=torch.arange(n,device=device)
    mask=(docs[ids,None]==docs[None,:]) & (all_ids[None,:]<=ids[:,None])
    if window is not None:mask &= pos[ids,None]-pos[None,:]<window
    needed=torch.where(mask.any(0))[0]
    values,record=fetch(source,needed,n)
    qindex=torch.searchsorted(needed,ids)
    meta=dict(qindex=qindex,qpos=pos[ids],kpos=pos[needed],mask=mask[:,needed])
    out=block_queries(block,values,meta['qindex'],meta['qpos'],meta['kpos'],meta['mask'])
    return dict(output=out,values=values,transfer=record,metadata=meta,stats=transfer_stats(record,source.shape[1]))


def replicated_global(block,values,lengths):
    """Resident patch replica, same block_queries math/compile policy as row.
    Reset original patch positions per document; no source fetch or copy loss.
    """
    outputs=[]
    for doc in values.split(lengths):
        ids=torch.arange(len(doc),device=values.device)
        outputs.append(block_queries(block,doc,ids,ids.clone(),ids.clone(),ids[:,None]>=ids[None,:]))
    return torch.cat(outputs)


def ordinary_backward(record,block,dy):
    grads=torch.autograd.grad(record['output'],[record['values'],*block.parameters()],dy)
    for p,g in zip(block.parameters(),grads[1:]):p.grad=g
    return fetch_backward(grads[0],record['transfer'])


def cross_stats(record,width):
    rows=[transfer_stats(record['transfer'],width),transfer_stats(record['conversion'],width)]
    if record['qrecord'] is not None:rows.append(transfer_stats(record['qrecord'],width))
    return {key:sum(r[key] for r in rows) for key in rows[0]}


def reduce_parameter_gradients(model,mode='individual'):
    params=list(model.parameters())
    if mode=='bucket':
        if any(p.grad.dtype!=torch.float32 for p in params):
            raise ValueError('BLT single bucket currently supports FP32 gradients only')
        bucket=torch.cat([p.grad.reshape(-1) for p in params])
        dist.all_reduce(bucket)
        offset=0
        for p in params:
            p.grad=bucket[offset:offset+p.numel()].view_as(p);offset+=p.numel()
    elif mode=='individual':
        for p in params:p.grad=p.grad.contiguous();dist.all_reduce(p.grad)
    else:raise ValueError(mode)


def train_step(model,optimizer,local_tokens,lengths,patches,organizations=('grouped','grouped'),profile=False,gradient_mode='individual',global_strategy='replicated',reuse_global_mapping=False):
    n=sum(lengths);pcount=sum(map(len,patches));device=local_tokens.device;world=dist.get_world_size()
    ids=row_ids(n,device);pids=row_ids(pcount,device);width=model.embedding.embedding_dim
    optimizer.zero_grad(set_to_none=True);times={};stamp=None
    def begin():
        if profile:torch.cuda.synchronize();return time.perf_counter()
    def end(key,t):
        if profile:torch.cuda.synchronize();times[key]=times.get(key,0)+(time.perf_counter()-t)*1000
    embedded=model.embedding(local_tokens)
    enc=ordinary_forward(model.encoder,embedded.detach(),lengths,model.local_window)
    encoder=cross_view(model,'encoder');decoder=cross_view(model,'decoder')
    em=metadata(lengths,patches,'encoder',model.encoder_window,device)
    dm=metadata(lengths,patches,'decoder',model.decoder_window,device)
    t=begin();er=forward(Plan(organizations[0],'encoder',model.encoder_window),encoder,enc['output'].detach(),None,em);end('encoder_cross',t)
    assert global_strategy in ('row','replicated')
    t=begin()
    if global_strategy=='replicated':
        pooled=gather_output(er['flat'],pids,pcount).detach().requires_grad_(True)
        end('global_materialize',t);t=begin()
        latent=pooled
        for block in model.global_stack:
            latent=replicated_global(block,latent,list(map(len,patches)))
    else:
        global_records=[];latent=er['flat']
        for block in model.global_stack:
            # Fresh numerical values per independent layer; optional map reuse is step-local.
            record=ordinary_forward(block,latent.detach(),list(map(len,patches)),None,reuse=global_records[0] if reuse_global_mapping and global_records else None)
            global_records.append(record);latent=record['output']
    end('global',t)
    t=begin();dr=forward(Plan(organizations[1],'decoder',model.decoder_window),decoder,latent.detach(),enc['output'].detach(),dm,source_replicated=global_strategy=='replicated');end('decoder_cross',t)
    dec=ordinary_forward(model.decoder,dr['flat'].detach(),lengths,model.local_window)
    logits=model.output(model.final_norm(dec['output'])).float()
    ends=torch.tensor(lengths,device=device).cumsum(0)-1
    valid=~torch.isin(ids,ends);next_ids=ids[valid]+1
    # Tokens are tiny exact integers<=259; float32 transport is lossless and
    # requires no token replication. Labels have no adjoint.
    labels,labelrecord=fetch(local_tokens[:,None].float(),next_ids,n)
    loss=F.cross_entropy(logits[valid],labels[:,0].long(),reduction='sum')/(n-len(lengths)) if valid.any() else logits.sum()*0
    total_loss=loss.detach().clone();dist.all_reduce(total_loss)
    headparams=[*model.final_norm.parameters(),*model.output.parameters()]
    grads=torch.autograd.grad(loss,[dec['output'],*headparams])
    for p,g in zip(headparams,grads[1:]):p.grad=g
    dcross=ordinary_backward(dec,model.decoder,grads[0])
    t=begin();dlatent,dquery=backward(dr,decoder,dcross,reduce_parameters=False);end('decoder_cross',t)
    t=begin()
    if global_strategy=='replicated':
        gp=[p for block in model.global_stack for p in block.parameters()]
        grads=torch.autograd.grad(latent,[pooled,*gp],dlatent)
        for p,g in zip(gp,grads[1:]):p.grad=g
        end('global',t);t=begin()
        dpool=gather_backward(grads[0],pids)
        end('global_materialize',t);t=begin()
    else:
        dpool=dlatent
        for block,record in reversed(list(zip(model.global_stack,global_records))):
            dpool=ordinary_backward(record,block,dpool)
    end('global',t)
    t=begin();dsource,_=backward(er,encoder,dpool,reduce_parameters=False);end('encoder_cross',t)
    dh=dsource+dquery
    dembed=ordinary_backward(enc,model.encoder,dh)
    model.embedding.weight.grad=torch.autograd.grad(embedded,model.embedding.weight,dembed)[0]
    reduce_parameter_gradients(model,gradient_mode)
    stats=dict(encoder_halo=enc['stats'],decoder_halo=dec['stats'],next_label=transfer_stats(labelrecord,1,False),
        encoder_cross=cross_stats(er,width),decoder_cross=cross_stats(dr,width),
        global_strategy=global_strategy,global_mapping_reuse=bool(reuse_global_mapping and global_strategy=='row'),global_metadata_objects=len({id(r['metadata']) for r in global_records}) if global_strategy=='row' else 0,global_transfer_maps=len({id(r['transfer']) for r in global_records}) if global_strategy=='row' else 0,global_values_leaves=len({id(r['values']) for r in global_records}) if global_strategy=='row' else 0,global_patch_gather=(dict(forward_payload_bytes=len(pids)*(world-1)*width*4,row_ids_bytes=len(pids)*(world-1)*8,counts_bytes=(world-1)*8,reverse_allreduce_tensor_bytes=pcount*width*4) if global_strategy=='replicated' else None),
        global_halo=({key:sum(record['stats'][key] for record in global_records) for key in global_records[0]['stats']} if global_strategy=='row' else None),global_layers=len(model.global_stack),global_halo_by_layer=[record['stats'] for record in global_records] if global_strategy=='row' else None,global_vjp_order=list(reversed(range(len(model.global_stack)))),decoder_source_policy=dr['stats']['source_policy'],
        final_parameter_allreduce_tensor_bytes=sum(p.numel()*p.element_size() for p in model.parameters()),parameter_sum_calls=1 if gradient_mode=='bucket' else len(list(model.parameters())),loss_allreduce_tensor_bytes=4,
        token_allgather_bytes=0,byte_activation_gather_bytes=0)
    return dict(logits=logits.detach(),loss=total_loss,encoder_hidden_grad=dh,embedding_input_grad=dembed,stats=stats,profile_ms=times)
