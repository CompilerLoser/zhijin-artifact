"""BLT cross-attention subgraphs; serial numerical oracle and trainable modules.
Ordinary encoder/global/decoder transformer blocks are outside this package.
Math follows models.blt_reference (same pinned official source/license).
"""
import torch
from torch import nn
from models.blt_reference import Cross,patch_ids,patch_mask


def metadata(lengths,patches,side,window,device):
    n=sum(lengths);pcount=sum(len(p) for p in patches)
    qcount=pcount if side=='encoder' else n
    scount=n if side=='encoder' else pcount
    mask=torch.zeros(qcount,scount,dtype=torch.bool,device=device)
    pool=torch.zeros(pcount,n,dtype=torch.bool,device=device)
    anchor=[];bstart=pstart=0
    for nbytes,p in zip(lengths,patches):
        p=torch.tensor(p,device=device);assert p[0]==1 and p.sum()==nbytes+1 and (p>0).all()
        enc=patch_ids(p,nbytes);dec=patch_ids(p[1:],nbytes);pi=torch.arange(len(p),device=device)
        pool[pstart:pstart+len(p),bstart:bstart+nbytes]=pi[:,None]==enc[None,:]
        if side=='encoder':
            mask[pstart:pstart+len(p),bstart:bstart+nbytes]=patch_mask(pi,enc,window)
            anchor.extend((bstart+(p.cumsum(0)-1).clamp(max=nbytes-1)).tolist())
        else:
            mask[bstart:bstart+nbytes,pstart:pstart+len(p)]=patch_mask(dec,pi,window)
            anchor.extend((pstart+dec).tolist())
        bstart+=nbytes;pstart+=len(p)
    return dict(mask=mask,pool=pool,anchor=torch.tensor(anchor,device=device),queries=qcount,sources=scount)


class BLTCross(nn.Module):
    def __init__(self,side,width=16,heads=2):
        super().__init__();self.side=side
        if side=='encoder':self.pool_projection=nn.Linear(width,width,bias=False)
        self.cross=Cross(width,heads)

    def local(self,source,query,row_ids,source_ids,meta):
        # Zero-population ranks still take part in communication and parameter sum.
        if len(row_ids)==0:
            zero=source.sum()*0+sum(p.sum()*0 for p in self.parameters())
            if query is not None:zero=zero+query.sum()*0
            return source.new_zeros((0,source.shape[1]))+zero
        mask=meta['mask'][row_ids][:,source_ids]
        if self.side=='encoder':
            membership=meta['pool'][row_ids][:,source_ids].to(source.dtype)
            pooled=membership@source/membership.sum(1,keepdim=True).clamp_min(1)
            query=self.pool_projection(pooled)
        return query+self.cross(query,source,mask)  # preserve upstream double residual

    def forward(self,source,query,meta):
        return self.local(source,query,torch.arange(meta['queries'],device=source.device),torch.arange(meta['sources'],device=source.device),meta)
