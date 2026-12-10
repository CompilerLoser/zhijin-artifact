"""One or two reduced CSA/r4 DSK LM, random FP32 research parameters, not published size.
Head equations: fixed official materials/dsk/inference/model.py ParallelHead.hc_head
and Transformer.forward (60d8d70770c6776ff598c94bb586a859a38244f1).
Inference's last-position projection is extended to every training position.
Existing core is the qualified ratio4 research adapter, not ratio128 or MTP.
"""
import torch
from torch import nn
from torch.nn import functional as F
from models.dsk_layer import ReferenceLayer
from models.dsk_row import RowLayer

class DSKLM(nn.Module):
    def __init__(self,c,lengths,distributed=False,device='cuda',seed=314,num_layers=1,ratios=None):
        super().__init__();self.c=dict(c);self.max_tokens=4096
        with torch.random.fork_rng(devices=[torch.cuda.current_device()] if str(device).startswith('cuda') else []):
            torch.manual_seed(seed)
            self.embedding=nn.Embedding(c['vocab_size'],c['width'],device=device)
            self.head=nn.Linear(c['width'],c['vocab_size'],bias=False,device=device)
            nn.init.normal_(self.embedding.weight,std=.02);nn.init.normal_(self.head.weight,std=.02)
            self.hc_head_fn=nn.Parameter(torch.randn(c['hc_mult'],c['hc_mult']*c['width'],device=device)*.02)
            self.hc_head_scale=nn.Parameter(torch.tensor([.01],device=device))
            self.hc_head_base=nn.Parameter(torch.zeros(c['hc_mult'],device=device))
            self.norm=nn.Parameter(torch.ones(c['width'],device=device))
        if ratios is not None:num_layers=len(ratios)
        self.ratios=list(ratios) if ratios is not None else [4]*num_layers
        assert all(r in (4,128) for r in self.ratios)
        if num_layers not in (1,2):raise ValueError('Research wrapper supports one or two independent CSA layers')
        from models.dsk_hca import HCAReference,HCARowLayer
        def make(i,ratio):
            cls=(RowLayer if distributed else ReferenceLayer) if ratio==4 else (HCARowLayer if distributed else HCAReference)
            return cls(c,lengths,'O',device=device).initialize(seed+i)
        self.layers=nn.ModuleList([make(i,r) for i,r in enumerate(self.ratios)])

    @property
    def core(self):
        if len(self.layers)!=1:raise ValueError('Use layers for the two-layer wrapper')
        return self.layers[0]

    def embed(self,tokens):
        return self.embedding(tokens).unsqueeze(1).repeat(1,self.c['hc_mult'],1)

    def logits(self,x):
        c=self.c;flat=x.float().flatten(1)
        mixes=F.linear(flat,self.hc_head_fn)*torch.rsqrt(flat.square().mean(-1,keepdim=True)+c['norm_eps'])
        pre=torch.sigmoid(mixes*self.hc_head_scale+self.hc_head_base)+c['hc_eps']
        merged=(pre.unsqueeze(-1)*x.float()).sum(1)
        normed=merged*torch.rsqrt(merged.square().mean(-1,keepdim=True)+c['norm_eps'])*self.norm
        return self.head(normed)

    def forward(self,tokens,lengths):
        assert sum(lengths)==len(tokens)<=self.max_tokens
        starts=torch.zeros(len(tokens),device=tokens.device,dtype=torch.bool)
        starts[torch.tensor([0]+list(torch.tensor(lengths).cumsum(0).tolist())[:-1],device=tokens.device)]=True
        y=self.embed(tokens);kl_total=None;self.activation_inputs=[]
        for core in self.layers:
            core.bind_lengths(lengths)
            if getattr(self,'audit_activations',False):
                y.retain_grad();self.activation_inputs.append(y)
            y,kl=core(y,tokens,starts)
            kl_total=kl if kl_total is None else kl_total+kl
        return self.logits(y),kl_total

    def budget(self,tokens,world,plans=None):
        """Deliberately loose FP32 training budget, per rank; no core-plan claim.
        32B/parameter covers weights, grads, Adam states, SUM bucket and optimizer
        temporaries. 8 copies of *global* vocabulary logits conservatively cover
        logits, CE work, adjoints, serial oracle retained by the check. 4GiB margin
        covers this tiny core/communication/CUDA workspace, not arbitrary models.
        """
        assert 0<tokens<=self.max_tokens
        p=sum(p.numel() for p in self.parameters());core_p=sum(p.numel() for core in self.layers for p in core.parameters());margin=4*1024**3*len(self.layers)
        result=dict(token_upper_bound=self.max_tokens,observed_tokens=tokens,vocab=self.c['vocab_size'],parameters=p,layers=len(self.layers),fixed_embedding_head_parameter_optimizer_bytes=32*(p-core_p),core_parameter_optimizer_bytes=32*core_p,
                    parameter_optimizer_bucket_bytes=32*p,vocab_workspace_bytes=8*4*tokens*self.c['vocab_size'],
                    core_workspace_margin_bytes=margin,per_rank_bound_bytes=32*p+32*tokens*self.c['vocab_size']+margin,
                    world=world,note='Core Plan does not estimate embedding/head; includes full-token oracle logits conservatively, no TP head.')
        replicas=sum(p.query=='replicated' for p in plans) if plans is not None else 0
        extra=replicas*(tokens*self.c['hc_mult']*self.c['width']*4*8+tokens*self.c['width']*4*16+tokens*tokens*self.c['heads']*4*8)
        result['replicated_query_workspace_extra_bytes']=extra
        result['per_rank_bound_bytes']+=extra
        result['replicated_budget_note']='Additional full-token raw entry/normalized/projection and full query x KV score workspaces, never divided by world; existing vocab/head budget counted once; base generic core margin retained conservatively.'
        return result

def serial_loss(logits,kl,tokens,lengths):
    ends=torch.tensor(lengths,device=tokens.device).cumsum(0)-1
    valid=torch.ones(len(tokens),device=tokens.device,dtype=torch.bool);valid[ends]=False
    rows=torch.where(valid)[0]
    ce=F.cross_entropy(logits[rows],tokens[rows+1],reduction='sum')/len(rows)
    return ce+kl.mean(),ce
