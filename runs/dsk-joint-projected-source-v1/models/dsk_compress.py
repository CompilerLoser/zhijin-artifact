"""DSK ratio-4 overlapping compressor, adapted from existing deepseek_torch.py.
Standalone defaults: width=32, dim=16, rope_dim=8, eps=1e-6, theta=10000.
The decoder adapter takes dimensions and YaRN/RoPE from its configuration.
Valid full blocks only; no padded output rows. No weights downloaded.
Research branch order is current/previous; official checkpoint channels are
previous/current and require a joint kv/gate/ape branch permutation. Ratio128
is a different non-overlapping mechanism and is not implemented here.
"""
import torch


def metadata(lengths, device):
    lengths = torch.tensor(lengths, device=device, dtype=torch.long)
    starts = lengths.cumsum(0)-lengths
    origins = torch.repeat_interleave(starts, lengths)
    pos = torch.arange(origins.numel(), device=device)-origins
    ends = torch.where((pos+1)%4 == 0)[0]
    branches = torch.arange(2, device=device)
    ids = ends[:,None,None]-(branches[None,:,None]+1)*4+1+torch.arange(4,device=device)[None,None]
    valid = (pos[ends,None] >= (branches[None]+1)*4-1).expand(-1,-1)
    mask = valid[:,:,None].expand(-1,-1,4)
    return pos, ends, ids.clamp(min=0), mask


class Compressor(torch.nn.Module):
    def __init__(self, width=32, dim=16, device='cuda'):
        super().__init__()
        self.dim = dim
        self.kv = torch.nn.Parameter(torch.randn(width,2*dim,device=device)*.02)
        self.gate = torch.nn.Parameter(torch.randn(width,2*dim,device=device)*.02)
        self.bias = torch.nn.Parameter(torch.randn(4,2,dim,device=device)*.01)
        self.norm = torch.nn.Parameter(torch.ones(dim,device=device))

    def finish(self, value, end_pos):
        value = value*torch.rsqrt(value.square().mean(-1,keepdim=True)+1e-6)*self.norm
        freq = 10000.**(-torch.arange(0,8,2,device=value.device)/8)
        angle = (end_pos-3)[:,None]*freq
        pair = value[:,-8:].reshape(-1,4,2)
        a,b = pair.unbind(-1)
        rot = torch.stack((a*angle.cos()-b*angle.sin(),a*angle.sin()+b*angle.cos()),-1)
        return torch.cat((value[:,:-8],rot.flatten(1)),1)

    def forward(self, unique, inverse, mask, end_pos):
        # Project deduplicated rows once, then gather each use and branch.
        projected = (unique@self.kv.to(unique.dtype)).reshape(-1,2,self.dim)
        logits = (unique@self.gate.to(unique.dtype)).reshape(-1,2,self.dim)
        branches = torch.arange(2,device=unique.device)[None,:,None]
        values = projected.float()[inverse,branches]
        z = logits.float()[inverse,branches]+self.bias.permute(1,0,2)[None]
        z = z.masked_fill(~mask[:,:,:,None],-torch.inf)
        prob = z.flatten(1,2).softmax(1).reshape_as(z)
        compressed = (prob*values).sum((1,2)).to(unique.dtype)
        return self.finish(compressed,end_pos)

    def reference(self, x, lengths):
        # Independent per-document, per-block loops for numerical oracle only.
        outputs=[]; start=0
        projected=(x@self.kv).reshape(-1,2,self.dim)
        logits=(x@self.gate).reshape(-1,2,self.dim)
        for length in lengths:
            for end in range(3,length,4):
                vals=[]; gates=[]
                for branch in range(2):
                    if end < (branch+1)*4-1: continue
                    lo=start+end-(branch+1)*4+1
                    vals.append(projected[lo:lo+4,branch])
                    gates.append(logits[lo:lo+4,branch]+self.bias[:,branch])
                weights=torch.cat(gates).softmax(0)
                y=(weights*torch.cat(vals)).sum(0,keepdim=True)
                outputs.append(self.finish(y,torch.tensor([end],device=x.device)))
            start+=length
        return torch.cat(outputs)
