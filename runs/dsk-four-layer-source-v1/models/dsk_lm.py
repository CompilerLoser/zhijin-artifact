"""One/two-layer or fixed four-layer CSA/HCA DSK LM, random FP32 research parameters, not published size.
Head equations: fixed official materials/dsk/inference/model.py ParallelHead.hc_head
and Transformer.forward (60d8d70770c6776ff598c94bb586a859a38244f1).
Inference's last-position projection is extended to every training position.
Uses reduced CSA4/HCA128 math; not published full-size weights or MTP.
"""
import torch
from torch import nn
from torch.nn import functional as F
from models.dsk_layer import ReferenceLayer
from models.dsk_row import RowLayer

class DSKLM(nn.Module):
    def __init__(self,c,lengths,distributed=False,device='cuda',seed=314,num_layers=1,ratios=None,max_tokens=4096):
        super().__init__();self.c=dict(c);self.max_tokens=int(max_tokens);assert 0<self.max_tokens<=8192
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
        if num_layers not in (1,2) and not (ratios is not None and self.ratios==[4,128,4,128]):raise ValueError('Supported depths:1/2 or explicit [4,128,4,128]')
        self.layer_seeds=[seed+i for i in range(num_layers)]
        from models.dsk_hca import HCAReference,HCARowLayer
        def make(i,ratio):
            cls=(RowLayer if distributed else ReferenceLayer) if ratio==4 else (HCARowLayer if distributed else HCAReference)
            return cls(c,lengths,'O',device=device).initialize(seed+i)
        self.layers=nn.ModuleList([make(i,r) for i,r in enumerate(self.ratios)])

    @property
    def core(self):
        if len(self.layers)!=1:raise ValueError('Use layers for the multi-layer wrapper')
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

    def budget(self,tokens,world,plans=None,mode='validation'):
        """Conservative eager workspace estimate, not a liveness proof."""
        assert 0<tokens<=self.max_tokens and mode in ('training','validation')
        c=self.c;p=sum(p.numel() for p in self.parameters());rows=(tokens+world-1)//world
        queries=[p.query for p in plans] if plans is not None else ['row']*len(self.layers)
        def core_workspace(query,ratio,local_rows):
            q=tokens if query=='replicated' else local_rows
            return dict(query_rows=q,score_bytes=q*tokens*c['heads']*4*8,
                activation_bytes=q*c['hc_mult']*c['width']*4*32,
                source_bank_bytes=tokens*4*8*(c['width']+c['head_dim']+(c['index_dim'] if ratio==4 else 0)),
                entry_bytes=tokens*c['hc_mult']*c['width']*4*8 if query=='replicated' else 0)
        cores=[core_workspace(q,ratio,rows) for q,ratio in zip(queries,self.ratios)]
        def total_core(cs):return sum(sum(v for k,v in x.items() if k.endswith('_bytes')) for x in cs)
        persistent=32*p;vocab=8*4*rows*c['vocab_size'];reserve=2*1024**3
        training=persistent+vocab+total_core(cores)+reserve
        # Separate full serial model/optimizer and global logits/core workspaces.
        oracle_cores=[core_workspace('row',ratio,tokens) for ratio in self.ratios]
        oracle=persistent+8*4*tokens*c['vocab_size']+total_core(oracle_cores) if mode=='validation' else 0
        return dict(token_upper_bound=self.max_tokens,observed_tokens=tokens,world=world,mode=mode,parameters=p,
            parameter_optimizer_bucket_bytes=persistent,head_local_rows=rows,vocab_workspace_bytes=vocab,
            cores=cores,runtime_reserve_bytes=reserve,training_only_bytes=training,oracle_extra_bytes=oracle,
            per_rank_bound_bytes=training+oracle,work_budget_bytes=36*1024**3,
            note='Head remains external row layout;8FP32 local-vocab buffers.32B/parameter includes Adam/SUM/update temps once perresident model. Fullquery core and entry never divided byworld. One2GiB runtime reserve; oracle adds separate full model/global buffers only in validation mode. Conservative estimate, no generic guarantee.')

def serial_loss(logits,kl,tokens,lengths):
    ends=torch.tensor(lengths,device=tokens.device).cumsum(0)-1
    valid=torch.ones(len(tokens),device=tokens.device,dtype=torch.bool);valid[ends]=False
    rows=torch.where(valid)[0]
    ce=F.cross_entropy(logits[rows],tokens[rows+1],reduction='sum')/len(rows)
    return ce+kl.mean(),ce
