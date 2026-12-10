"""Small H-Net-local training utilities; shared transport is unchanged."""
import os
from pathlib import Path
import torch
import torch.distributed as dist

def sum_gradient_bucket(parameters):
    params=list(parameters)
    assert all(p.dtype==torch.float32 for p in params)
    flat=torch.cat([(p.grad if p.grad is not None else torch.zeros_like(p)).reshape(-1) for p in params])
    dist.all_reduce(flat,op=dist.ReduceOp.SUM)
    offset=0
    for p in params:
        p.grad=flat[offset:offset+p.numel()].view_as(p);offset+=p.numel()
    return dict(calls=1,elements=offset,bytes=offset*4,dtype='float32',operation='SUM')

def compile_latent(core):
    # Document boundaries/counts stay outside. One local causal attention/MLP
    # graph accepts dynamic selected-row sizes, sharing parameters with eager.
    root=Path('/opt/cfp-workspace/packages/hnet-inductor')/('rank'+os.environ.get('RANK','0'))
    root.mkdir(parents=True,exist_ok=True);os.environ['TORCHINDUCTOR_CACHE_DIR']=str(root)
    import torch._inductor.config
    torch._inductor.config.triton.cudagraphs=False
    object.__setattr__(core.latent,'_compiled_document',torch.compile(core.latent.document,fullgraph=True,dynamic=True))
    return 'inductor-local-latent-dynamic-no-cudagraph-v1'

def compilation_counts():
    from torch._dynamo.utils import counters,compilation_time_metrics
    return dict(unique_graphs=int(counters['stats']['unique_graphs']),graph_breaks=sum(counters['graph_break'].values()),
        compile_runtime_seconds={k:sum(v) for k,v in compilation_time_metrics.items()})

def lm_budget(max_tokens,parameter_elements):
    # Tiny width16/state16/expand2/256-byte logits, FP32. Includes simultaneous
    # local activations, replication/transport adjoints and conservative saved
    # arrays for TWO official Mamba stages. This is distinct from core-only cost.
    parts=dict(parameters_grad_adam_bucket=parameter_elements*4*6,
        embedding_outer_and_core_activations=max_tokens*16*4*128,
        mamba_states_and_scratch=2*max_tokens*2*16*16*4*12,
        latent_score_and_adjoints=2*max_tokens*max_tokens*4*3,
        logits_loss_and_adjoint=max_tokens*256*4*4,
        transport_buffers=max_tokens*16*4*16,
        runtime_reserve=2*1024**3)
    return dict(max_tokens=max_tokens,width=16,state=16,precision='float32',parts=parts,estimated_bytes=sum(parts.values()),
        scope='one tiny m1/T1/m1 LM; conservative sum including replicated outer stages, not a general LM guarantee')
