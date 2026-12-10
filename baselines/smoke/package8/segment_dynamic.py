"""Explicit neighbor halo custom op inside AutoParallel local_map. No CFP imports."""
import torch
import torch.distributed as dist
from torch.distributed.tensor import Shard,Replicate
from torch.distributed._tensor.experimental import local_map

from segment_layer import halo

def make_dynamic_segment_class(base,c,lengths,mesh):
    world=dist.get_world_size();n=sum(lengths);block=n//world
    assert n%world==0 and block>=7
    cap=(block+3)//4+1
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
        active=mask.any((1,2))
        logits=torch.where(active[:,None,None,None],logits.masked_fill(~mask[:,:,:,None],-torch.inf),0.)
        values=torch.where(mask[:,:,:,None],values,0.)
        prob=logits.flatten(1,2).softmax(1).reshape_as(logits)
        y=(values*prob).sum((1,2))
        y=y*torch.rsqrt(y.square().mean(-1,keepdim=True)+c['norm_eps'])*norm
        angle=(pos-3)[:,None]*freq
        rd=c['rope_dim'];a,b=y[:,-rd:].reshape(-1,rd//2,2).unbind(-1)
        rot=torch.stack((a*angle.cos()-b*angle.sin(),a*angle.sin()+b*angle.cos()),-1)
        return torch.cat((y[:,:-rd],rot.flatten(1)),1).reshape(-1,cap,dim)
    class Segment(base):
        def compress(self,prefix,x,position):
            p=self.p
            token=torch.arange(n,device=x.device)
            valid_end=(position+1)%4==0
            owners=torch.arange(world,device=x.device)[:,None]
            candidates=torch.where(valid_end[None] & (token[None]//block==owners),token[None],n+8)
            ends=-torch.topk(-candidates,cap,dim=1,sorted=True)[0]
            end_pos=position[ends.clamp(max=n-1)]
            branch=torch.arange(2,device=x.device)
            global_ids=ends[:,:,None,None]-(branch[None,None,:,None]+1)*4+1+torch.arange(4,device=x.device)[None,None,None,:]
            ids=(global_ids-(torch.arange(world,device=x.device)[:,None,None,None]*block-7)).clamp(0,block+6)
            mask=((ends<n)[:,:,None] & (end_pos[:,:,None]>=(branch[None,None]+1)*4-1))[:,:,:,None].expand(-1,-1,-1,4)
            y=compress(x,p[prefix+'kv'],p[prefix+'gate'],p[prefix+'bias'],p[prefix+'norm'],self.frequency,ids,mask,end_pos)
            return y.flatten(0,1),ends.flatten()
    return Segment
