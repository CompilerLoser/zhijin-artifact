"""Tiny m1/T1/m1 byte LM: official Mamba2 outer blocks, H-Net dynamic core.
Outer stages are replicated in the first distributed correctness implementation.
"""
import torch
from torch import nn
from torch.nn import functional as F
import torch.distributed as dist
from models.hnet_scan import mamba2_class
from models.hnet_reference import HNetCore
from models.hnet_distributed import DistributedHNet,stats
from cfp.runtime.transport import fetch,fetch_backward

class MambaStage(nn.Module):
    def __init__(self,width=16,state=16,headdim=16,chunk_size=64):
        super().__init__()
        self.norm=nn.RMSNorm(width,eps=1e-5)
        self.mixer=mamba2_class()(width,d_state=state,d_conv=4,expand=2,headdim=headdim,ngroups=1,chunk_size=chunk_size,use_mem_eff_path=False)
        self.final_norm=nn.RMSNorm(width,eps=1e-5)
    def forward(self,x,lengths):
        # Independent calls reset both causal conv and SSM state per document.
        # Upstream use_mem_eff_path=False uses torch depthwise conv if extension
        # is absent; no Mamba recurrence is replaced by attention or an oracle.
        out=[]
        for z in x.split(lengths):
            out.append(self.final_norm(z+self.mixer(self.norm(z)[None])[0]))
        return torch.cat(out)

class ByteHNet(nn.Module):
    def __init__(self,distributed=False):
        super().__init__()
        self.embedding=nn.Embedding(256,16)
        self.encoder=MambaStage()
        self.core=DistributedHNet(ema_kernel='official') if distributed else HNetCore(ema_kernel='official')
        self.decoder=MambaStage()
        self.head=nn.Linear(16,256,bias=False)
    def valid(self,tokens,lengths):
        valid=torch.ones(len(tokens),device=tokens.device,dtype=torch.bool)
        valid[torch.tensor(lengths,device=tokens.device).cumsum(0)-1]=False
        return valid
    def forward(self,tokens,lengths):
        encoded=self.encoder(self.embedding(tokens),lengths);encoded.retain_grad();self.encoded=encoded
        core=self.core(encoded,lengths);logits=self.head(self.decoder(core['output'],lengths))
        valid=self.valid(tokens,lengths)
        ce=F.cross_entropy(logits[valid],tokens.roll(-1)[valid])
        return dict(logits=logits,loss=ce+.01*core['aux_loss'],ce=ce,core=core)
    def execute(self,local_tokens,lengths,plan,invocation=0):
        n=sum(lengths);rank=dist.get_rank();world=dist.get_world_size();block=(n+world-1)//world;lo=rank*block
        token_values,tr=fetch(local_tokens[:,None].float(),torch.arange(n,device=local_tokens.device),n)
        tokens=token_values[:,0].long()
        encoded=self.encoder(self.embedding(tokens),lengths);encoded.retain_grad();self.encoded=encoded
        x=encoded[lo:lo+len(local_tokens)].detach().requires_grad_(True)
        core=self.core.execute(x,lengths,plan,invocation)
        decoder_input,dr=fetch(core['output'].detach(),torch.arange(n,device=tokens.device),n)
        logits=self.head(self.decoder(decoder_input,lengths))
        valid=self.valid(tokens,lengths);positions=torch.arange(lo,lo+len(local_tokens),device=tokens.device);positions=positions[valid[positions]]
        ce=F.cross_entropy(logits[positions],tokens.roll(-1)[positions],reduction='sum')/valid.sum()
        self.lm_record=(encoded,x,core,decoder_input,dr,ce,lo)
        self.communication=dict(outer='replicated Mamba encoder/decoder and LM head; row core',token_entry=stats(tr),core_output_gather=stats(dr),core=self.core.communication,
            outer_parameter_allreduce_elements=sum(p.numel() for name,p in self.named_parameters() if not name.startswith('core.')))
        return dict(logits=logits[lo:lo+len(local_tokens)],loss=ce+.01*core['aux_loss'],ce=ce,core=core)
    def execute_backward(self):
        encoded,x,core,decoder_input,dr,ce,lo=self.lm_record
        ce.backward()
        dy=fetch_backward(decoder_input.grad,dr)
        self.core.execute_backward((core['output']*dy).sum()+.01*core['aux_loss'],reduce_parameters=False)
        dencoded=torch.zeros_like(encoded);dencoded[lo:lo+len(x)]=x.grad
        encoded.backward(dencoded)
        from models.hnet_training import sum_gradient_bucket
        self.communication['parameter_bucket']=sum_gradient_bucket(self.parameters())
        self.lm_record=None
