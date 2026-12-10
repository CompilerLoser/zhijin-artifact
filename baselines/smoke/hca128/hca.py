"""Differentiable HCA128 core; no inference state/cache/quantization kernel."""
import torch
from official_freqs import precompute_freqs_cis
RATIO=128

def metadata(lengths,device):
 lens=torch.tensor(lengths,device=device,dtype=torch.long)
 origins=torch.repeat_interleave(lens.cumsum(0)-lens,lens)
 pos=torch.arange(sum(lengths),device=device)-origins
 ends=torch.where((pos+1)%128==0)[0]
 ids=ends[:,None]-127+torch.arange(128,device=device)[None]
 return pos,ends,ids

class HCA128(torch.nn.Module):
 def __init__(self,width=128,dim=32,device='cuda',rope_dim=16):
  super().__init__();self.dim=dim;self.rope_dim=rope_dim
  # Same checkpoint matrix orientation [D,W], no two-branch concatenation.
  self.wkv=torch.nn.Parameter(torch.randn(dim,width,device=device)*.02)
  self.wgate=torch.nn.Parameter(torch.randn(dim,width,device=device)*.02)
  self.ape=torch.nn.Parameter(torch.randn(128,dim,device=device)*.01)
  self.norm=torch.nn.Parameter(torch.ones(dim,device=device))
 def frequencies(self,seqlen,device):
  return precompute_freqs_cis(self.rope_dim,seqlen,65536,160000.,16.,32.,1.).to(device)
 def project(self,x):
  return torch.cat((torch.nn.functional.linear(x,self.wkv),torch.nn.functional.linear(x,self.wgate)),1)
 def finish(self,u,starts):
  v=u*torch.rsqrt(u.square().mean(-1,keepdim=True)+1e-6)*self.norm
  # Frame is document-local. Scaling is applied even below original_seq_len, as official.
  size=int(starts.max().item())+1 if starts.numel() else 1
  cis=self.frequencies(size,v.device)[starts]
  pairs=torch.view_as_complex(v[:,-self.rope_dim:].contiguous().reshape(len(v),self.rope_dim//2,2))
  rot=torch.view_as_real(pairs*cis).flatten(1)
  return torch.cat((v[:,:-self.rope_dim],rot),1)
 def pool(self,projected,inverse,starts):
  value,gate=projected.split(self.dim,dim=1)
  u=(value[inverse]*(gate[inverse]+self.ape[None]).softmax(1)).sum(1)
  return self.finish(u,starts)
 def reference(self,x,lengths):
  # Independent document/block loop and real-valued rotation; only frequency rule shared.
  value=torch.nn.functional.linear(x,self.wkv);gate=torch.nn.functional.linear(x,self.wgate)
  out=[];base=0;freq=self.frequencies(max(lengths),x.device)
  for length in lengths:
   for start in range(0,length-127,128):
    v=value[base+start:base+start+128];z=gate[base+start:base+start+128]+self.ape
    u=(v*torch.softmax(z,dim=0)).sum(0)
    y=u*torch.rsqrt(torch.mean(u*u)+1e-6)*self.norm
    pairs=y[-self.rope_dim:].reshape(self.rope_dim//2,2);a,b=pairs.unbind(-1)
    cs,sn=freq[start].real,freq[start].imag
    rot=torch.stack((a*cs-b*sn,a*sn+b*cs),-1).flatten()
    out.append(torch.cat((y[:-self.rope_dim],rot)))
   base+=length
  return torch.stack(out) if out else x.new_empty((0,self.dim))
