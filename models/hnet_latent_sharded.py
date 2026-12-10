"""Standalone selected-row latent subgraph; no Router/Mamba/EMA execution.
Caller supplies the active LatentStack; explicit package transport dependency.
"""
import torch
from torch import nn
from torch.nn import functional as F
import torch.distributed as dist
from models.hnet_research import LatentStack
from cfp.runtime import transport
from cfp.runtime.reuse import apply_existing_transfer

def row_ids(n,device):
    size=(n+dist.get_world_size()-1)//dist.get_world_size();lo=dist.get_rank()*size
    return torch.arange(min(lo,n),min(lo+size,n),device=device)

def ranges(lengths):
    offset=0
    for n in lengths:yield offset,offset+n;offset+=n

def rope_at(layer,t,positions):
    phase=positions.float()[:,None]*layer.inv_freq[None,:]
    c,s=phase.cos().to(t.dtype),phase.sin().to(t.dtype)
    a,b=t[...,:layer.rotary_dim].chunk(2,-1)
    return torch.cat((a*c-b*s,a*s+b*c,t[...,layer.rotary_dim:]),-1)

def local_layer(layer,source,source_ids,queries,lengths):
    outputs=[];width=source.shape[-1]
    for lo,hi in ranges(lengths):
        qids=queries[(queries>=lo)&(queries<hi)]
        if not len(qids):continue
        # Fetch contains the complete prefix through this rank's last query.
        kids=source_ids[(source_ids>=lo)&(source_ids<=qids[-1])]
        z=source[torch.searchsorted(source_ids,qids)]
        normalized=layer.norm1(source[torch.searchsorted(source_ids,kids)])
        qn=normalized[qids-lo]
        qw,kw,vw=layer.qkv.weight.split(width)
        shape=lambda a:a.reshape(len(a),layer.heads,-1).transpose(0,1)
        q=rope_at(layer,shape(F.linear(qn,qw)),qids-lo)
        k=rope_at(layer,shape(F.linear(normalized,kw)),kids-lo)
        v=shape(F.linear(normalized,vw))
        mask=kids[None,:]<=qids[:,None]
        a=F.scaled_dot_product_attention(q,k,v,attn_mask=mask,dropout_p=0.)
        z=z+layer.out(a.transpose(0,1).reshape(len(qids),width))
        value,gate=layer.up(layer.norm2(z)).chunk(2,-1)
        outputs.append(z+layer.down(F.silu(gate)*value))
    return torch.cat(outputs) if outputs else source[:0]*0


def forward(model,local_x,lengths,strategy,reuse_mapping=False):
    """Row input -> row output plus explicit saved paired-backward record.
    Parameters replicated. Caller supplies a global-loss-scaled local cotangent.
    """
    n=sum(lengths);ids=row_ids(n,local_x.device);x=local_x.detach().requires_grad_(True)
    stats=[]
    def save(label,r):
        stats.append(dict(stage=label,send_counts=r.send_counts,recv_counts=r.recv_counts,
                          remote_rows=sum(r.send_counts),width=128 if label=='document_input' else 192,
                          protocol='counts -> IDs -> values; reverse values adjoint'))
    if strategy=='row':
        padded=torch.cat((x,model.pad_dimension.expand(len(x),-1)),-1);z=padded.detach();records=[];shared=None
        protocol=dict(counts_calls=0,ids_calls=0,value_calls=0,adjoint_calls=0,reuse_mapping=bool(reuse_mapping),scope='one latent invocation only')
        requested=[]
        for lo,hi in ranges(lengths):
            q=ids[(ids>=lo)&(ids<hi)]
            if len(q):requested.append(torch.arange(lo,int(q[-1])+1,device=x.device))
        requested=torch.cat(requested) if requested else ids[:0]
        for i,layer in enumerate(model.layers):
            if reuse_mapping and shared is not None:
                r=shared;source=apply_existing_transfer(z,r)
            else:
                source,r=transport.fetch(z,requested,n);protocol['counts_calls']+=1;protocol['ids_calls']+=1
                if reuse_mapping:shared=r
            protocol['value_calls']+=1
            y=local_layer(layer,source,requested,ids,lengths)
            records.append((source,r,y));save('layer'+str(i),r)
            stats[-1].update(metadata_reused=bool(reuse_mapping and i>0),protocol='values only; original map adjoint' if reuse_mapping and i>0 else 'counts -> IDs -> values; reverse values adjoint')
            z=y.detach()
        protocol['distinct_mapping_objects']=len({id(r) for _,r,_ in records})
        leaf=z.requires_grad_(True);out=model.final_norm(leaf)[:,:128]
        return out,dict(strategy=strategy,x=x,padded=padded,records=records,leaf=leaf,out=out,stats=stats,protocol_counts=protocol)
    if strategy!='document':raise ValueError(strategy)
    owned=[];local_lengths=[];owner_map=torch.empty(n,device=x.device,dtype=torch.long)
    for i,(lo,hi) in enumerate(ranges(lengths)):
        owner_map[lo:hi]=i%dist.get_world_size()
        if i%dist.get_world_size()==dist.get_rank():owned.append(torch.arange(lo,hi,device=x.device));local_lengths.append(hi-lo)
    owned=torch.cat(owned) if owned else ids[:0]
    source,r=transport.fetch(x.detach(),owned,n);save('document_input',r)
    computed=model(source,local_lengths) if local_lengths else source*0
    out,exit_record=transport.fetch_indexed(computed.detach(),owned,ids,owner_map)
    stats.append(dict(stage='document_output',send_counts=exit_record.send_counts,recv_counts=exit_record.recv_counts,width=128,remote_rows=sum(exit_record.send_counts)))
    return out,dict(strategy=strategy,x=x,source=source,fetch=r,computed=computed,exit=exit_record,stats=stats)

def paired_backward(record,gradient):
    if record['strategy']=='row':
        record['out'].backward(gradient);g=record['leaf'].grad
        for source,r,y in reversed(record['records']):
            y.backward(g);g=transport.fetch_backward(source.grad,r);record['protocol_counts']['adjoint_calls']+=1
        record['padded'].backward(g)
        return record['x'].grad
    g=transport.indexed_backward(gradient,record['exit']);record['computed'].backward(g)
    return transport.fetch_backward(record['source'].grad,record['fetch'])

def parameter_sum(model):
    params=list(model.parameters())
    bucket=torch.cat([(p.grad if p.grad is not None else torch.zeros_like(p)).flatten() for p in params])
    dist.all_reduce(bucket);offset=0
    for p in params:p.grad=bucket[offset:offset+p.numel()].view_as(p);offset+=p.numel()
    return dict(calls=1,elements=bucket.numel(),bytes=bucket.numel()*bucket.element_size(),op='SUM')
