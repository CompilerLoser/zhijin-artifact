"""Explicit neighbor halo custom op inside AutoParallel local_map. No CFP imports."""
import torch
import torch.distributed as dist
from torch.distributed.tensor import Shard,Replicate
from torch.distributed._tensor.experimental import local_map

def exchange(x,reverse=False):
    rank=dist.get_rank();world=dist.get_world_size()
    if not reverse:
        halo=torch.zeros((7,x.shape[1]),device=x.device,dtype=x.dtype)
        tail=x[-7:].contiguous();ops=[]
        if rank>0:ops.append(dist.P2POp(dist.irecv,halo,rank-1))
        if rank<world-1:ops.append(dist.P2POp(dist.isend,tail,rank+1))
        for w in dist.batch_isend_irecv(ops):w.wait()
        return torch.cat((halo,x))
    dx=x[7:].clone();back=torch.zeros_like(x[:7]);send=x[:7].contiguous();ops=[]
    if rank<world-1:ops.append(dist.P2POp(dist.irecv,back,rank+1))
    if rank>0:ops.append(dist.P2POp(dist.isend,send,rank-1))
    for w in dist.batch_isend_irecv(ops):w.wait()
    dx[-7:]+=back
    return dx

@torch.library.custom_op('cfp_baseline::halo',mutates_args=())
def halo(x:torch.Tensor,block:int)->torch.Tensor:
    return exchange(x)
@halo.register_fake
def _(x,block):
    return x.new_empty((x.shape[0]+7*(x.shape[0]//block),x.shape[1]))
@torch.library.custom_op('cfp_baseline::halo_backward',mutates_args=())
def halo_backward(g:torch.Tensor,block:int)->torch.Tensor:
    return exchange(g,True)
@halo_backward.register_fake
def _(g,block):
    return g.new_empty((g.shape[0]//(block+7)*block,g.shape[1]))
def setup(ctx,inputs,output):ctx.block=inputs[1]
def backward(ctx,g):return halo_backward(g,ctx.block),None
halo.register_autograd(backward,setup_context=setup)

def make_segment_class(base,c,lengths,mesh):
    world=dist.get_world_size();n=sum(lengths);block=n//world
    assert n%world==0 and block>=7
    ends=[];positions=[];start=0
    for length in lengths:
        for end in range(3,length,4):ends.append(start+end);positions.append(end)
        start+=length
    counts=[sum(e//block==r for e in ends) for r in range(world)]
    cap=max(counts);ii=[];mm=[];ep=[];valid=[]
    for r in range(world):
        rows=[k for k,e in enumerate(ends) if e//block==r]
        ids=torch.zeros(cap,2,4,dtype=torch.long)
        mask=torch.zeros(cap,2,4,dtype=torch.bool);mask[:,0]=True
        pos=torch.zeros(cap,dtype=torch.long)
        for j,k in enumerate(rows):
            for b in range(2):
                ids[j,b]=torch.arange(4)+ends[k]-(b+1)*4+1-(r*block-7)
                mask[j,b]=positions[k]>=(b+1)*4-1
            ids[j].clamp_(min=0,max=block+6);pos[j]=positions[k]
        ii.append(ids.tolist());mm.append(mask.tolist());ep.append(pos.tolist())
        valid.extend(range(r*cap,r*cap+len(rows)))
    @local_map(out_placements=((Shard(0),),),
        in_placements=((Shard(0),),(Replicate(),),(Replicate(),),(Replicate(),),(Replicate(),),(Replicate(),),(Shard(0),),(Shard(0),),(Shard(0),)),
        redistribute_inputs=True,device_mesh=mesh)
    def compress(x,kv,gate,bias,norm,freq,ids,mask,pos):
        dim=norm.shape[0]
        x=halo(x,block)
        ids=ids.flatten(0,1);mask=mask.flatten(0,1);pos=pos.flatten()
        br=torch.arange(2,device=x.device)[None,:,None]
        values=(x@kv).reshape(-1,2,dim)[ids,br]
        logits=(x@gate).reshape(-1,2,dim)[ids,br]+bias.reshape(4,2,dim).permute(1,0,2)[None]
        prob=logits.masked_fill(~mask[:,:,:,None],-torch.inf).flatten(1,2).softmax(1).reshape_as(logits)
        y=(values*prob).sum((1,2))
        y=y*torch.rsqrt(y.square().mean(-1,keepdim=True)+c['norm_eps'])*norm
        angle=(pos-3)[:,None]*freq
        rd=c['rope_dim'];a,b=y[:,-rd:].reshape(-1,rd//2,2).unbind(-1)
        rot=torch.stack((a*angle.cos()-b*angle.sin(),a*angle.sin()+b*angle.cos()),-1)
        return torch.cat((y[:,:-rd],rot.flatten(1)),1).reshape(-1,cap,dim)
    class Segment(base):
        def compress(self,prefix,x,position):
            p=self.p
            y=compress(x,p[prefix+'kv'],p[prefix+'gate'],p[prefix+'bias'],p[prefix+'norm'],self.frequency,
                torch.tensor(ii,device=x.device),torch.tensor(mm,device=x.device),torch.tensor(ep,device=x.device))
            y=y.flatten(0,1)[torch.tensor(valid,device=x.device)]
            y=torch.nn.functional.pad(y,(0,0,0,n//4-len(ends)))
            return y,torch.tensor(ends+[n+8]*(n//4-len(ends)),device=x.device)
    return Segment
