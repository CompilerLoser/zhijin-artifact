"""Fixed 128/192 m1/T6/m1 research/random-init H-Net, not published weights.
Cross-width pad/crop: pinned hnet/models/hnet.py forward innermost stage.
Outer Isotropic stages contain one official Mamba2 each; latent stack final
norm appears once, following official Isotropic.forward, NOT once per block.
"""
import torch
from torch import nn
from models.hnet_lm import ByteHNet,MambaStage
from models.hnet_reference import HNetCore,LatentAttention
CONFIG=dict(name='research-128-192-m1-T6-m1-v1',outer=128,latent=192,latent_layers=6,heads=4,head_dim=48,rope_dim=24,
            intermediate=512,state=128,expand=2,conv=4,mamba_headdim=64,chunk=64,vocab=256,max_tokens=4096,max_documents=16,
            precision='float32',local_policy='eager',official_kernel='ieee',target_ratio=4.)

class LatentStack(nn.Module):
    def __init__(self):
        super().__init__();c=CONFIG
        self.pad_dimension=nn.Parameter(torch.zeros(c['latent']-c['outer']))
        self.layers=nn.ModuleList([LatentAttention(c['latent'],c['heads']) for _ in range(c['latent_layers'])])
        for layer in self.layers:
            assert layer.rotary_dim==c['rope_dim'] and layer.down.in_features==c['intermediate']
            layer.final_norm=nn.Identity()
        self.final_norm=nn.RMSNorm(c['latent'],eps=1e-5)
    def forward(self,x,lengths):
        width=x.shape[-1]
        z=torch.cat((x,self.pad_dimension.expand(len(x),-1)),dim=-1)
        for layer in self.layers:z=layer(z,lengths)
        return self.final_norm(z)[:,:width]

class ResearchByteHNet(ByteHNet):
    """Only serial forward and the whole-LM execute_blocks driver are supported.
    The old internal core planner/distributed core API is deliberately separate.
    """
    def __init__(self):
        nn.Module.__init__(self);c=CONFIG;self.research_configuration=dict(c)
        assert c['outer']*c['expand']%c['mamba_headdim']==0
        self.embedding=nn.Embedding(c['vocab'],c['outer'])
        self.encoder=MambaStage(c['outer'],c['state'],c['mamba_headdim'],c['chunk'])
        self.core=HNetCore(c['outer'],c['heads'],c['target_ratio'],ema_kernel='official')
        self.core.latent=LatentStack()
        self.decoder=MambaStage(c['outer'],c['state'],c['mamba_headdim'],c['chunk'])
        self.head=nn.Linear(c['outer'],c['vocab'],bias=False)
    def execute(self,*args,**kwargs):raise NotImplementedError('Use whole-LM execute_blocks; no nested tiny core planner')

def budget(max_tokens,parameter_elements,max_doc_bytes=None):
    c=CONFIG;n=max_tokens;outer=c['outer'];inner=c['latent'];depth=c['latent_layers'];expanded=outer*c['expand']
    max_doc_bytes=min(n,max_doc_bytes or n);sum_l2_bound=max_doc_bytes*n
    parts=dict(parameters_grad_adam_bucket=parameter_elements*4*8,
        outer_router_restore_activations=n*outer*4*128,
        latent_hidden_and_ffn=n*depth*(inner*16+c['intermediate']*16)*4,
        # At most N selected rows; conservative dense scores/adjoints even if
        # the selected SDPA backend avoids materializing all of these arrays.
        latent_score_and_adjoints=depth*c['heads']*sum_l2_bound*4*3,
        # Two stages; two full token x expanded x state arrays per stage.
        # This overcounts official chunk boundary states (N/chunk), plus
        # explicit projections and token scratch below. No width16 constants.
        mamba_state_scratch=2*n*expanded*c['state']*4*2,
        mamba_projection_and_conv=2*n*(expanded+2*c['state']+expanded//c['mamba_headdim'])*4*16,
        logits_loss_and_adjoint=n*c['vocab']*4*4,
        transport_buffers=n*outer*4*16,runtime_reserve=2*1024**3)
    return dict(max_tokens=n,max_doc_bytes=max_doc_bytes,sum_length_squared_bound=sum_l2_bound,configuration=dict(c),parts=parts,estimated_bytes=sum(parts.values()),
                scope='Conservative training bound across all whole-LM layouts; all N rows may be selected; oracle allocations separately observed. Endpoint not a measured guarantee.')
