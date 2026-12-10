"""Pure local FP32 math; collective boundaries and VJP sequencing remain outside."""
import torch
from torch._functorch import config
config.donated_buffer=False
# Disable Inductor FMA contraction consistently to retain eager precision casts.
torch._inductor.config.emulate_precision_casts=True

def projection(x,kv,gate):return torch.cat((x@kv,x@gate),dim=1)
def pool(bias,x,inv,mask,cols):
 d=x.shape[1]//4
 p=x[:,:2*d].reshape(-1,2,d);g=x[:,2*d:].reshape(-1,2,d)
 b=torch.arange(2,device=x.device)[None,:,None]
 values=p[inv,b];z=g[inv,b]+bias[:,:,cols].permute(1,0,2)[None]
 z=z.masked_fill(~mask[:,:,:,None],-torch.inf)
 prob=z.flatten(1,2).softmax(1).reshape_as(z)
 return (prob*values).sum((1,2))
def square_sum(u):return u.square().sum(-1,keepdim=True)
def rotate(v,pos,start,dim):
 nr=max(0,min(v.shape[1],dim-8-start));q=v[:,nr:]
 if q.shape[1]==0:return v
 pair=q.reshape(v.shape[0],-1,2);a,b=pair.unbind(-1)
 freq=10000.**(-(torch.arange(start+nr,start+v.shape[1],2,device=v.device)-(dim-8))/8)
 angle=(pos-3)[:,None]*freq
 rot=torch.stack((a*angle.cos()-b*angle.sin(),a*angle.sin()+b*angle.cos()),-1).flatten(1)
 return torch.cat((v[:,:nr],rot),1)
def finish(u,norm,pos):
 return rotate(u*torch.rsqrt(u.square().mean(-1,keepdim=True)+1e-6)*norm,pos,0,u.shape[1])
def feature_finish(u,total,norm,pos,start,dim):
 return rotate(u*torch.rsqrt(total/dim+1e-6)*norm,pos,start,dim)
# Same dynamic compile policy for full-feature and feature-local math.
projection=torch.compile(projection,dynamic=True)
pool=torch.compile(pool,dynamic=True)
square_sum=torch.compile(square_sum,dynamic=True)
finish=torch.compile(finish,dynamic=True)
feature_finish=torch.compile(feature_finish,dynamic=True)
