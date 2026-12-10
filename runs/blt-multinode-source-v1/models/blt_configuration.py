"""Named research size; tiny defaults remain in BLTCore unchanged."""
import hashlib,json

def research128():
    return dict(name='blt-research128-global6-fp32-eager-v1',width=128,heads=4,
                local_encoder_layers=1,global_layers=6,local_decoder_layers=1,
                ffn_multiple_of=8,ffn_hidden=344,encoder_window=2,decoder_window=2,
                local_window=64,dropout=0.,dtype='float32',adamw_eps=1e-5,
                rope_theta=10000.,norm_eps=1e-5,hash_embeddings=False,cross_k=1,
                scope='Research width/depth; not published size; explicit patch memberships')

def identity(configuration):
    return hashlib.sha256(json.dumps(configuration,sort_keys=True).encode()).hexdigest()

def make_research():
    from models.blt_reference import BLTCore
    c=research128()
    return BLTCore(**{k:c[k] for k in ['width','heads','global_layers','encoder_window','decoder_window','local_window']})


def training_budget(domain, parameter_elements=1797760):
    """Conservative per-rank FP32 research envelope, no row/world discount.

    Dense score bounds account for current dense masks despite byte window64.
    Use sum(doc_len**2)<=total*max_doc, and sum(patch_doc**2)<=total_patches**2.
    Oracle copies/graphs are separate and not charged to the training budget.
    """
    c=research128();n=domain['max_tokens'];p=domain['max_patches'];w=c['width'];h=c['heads'];depth=c['global_layers'];f=c['ffn_hidden']
    parts=dict(parameters_grad_adam_bucket=parameter_elements*4*8,
        global_hidden_ffn=p*depth*(w*24+f*12)*4,
        global_scores_adjoint=depth*h*p*p*4*4,
        byte_hidden_ffn=2*n*(w*24+f*12)*4,
        byte_dense_scores_adjoint=2*h*n*domain['max_doc_tokens']*4*4,
        cross_dense_scores_adjoint=2*h*n*p*4*4,
        cross_hidden_and_pool=(n+p)*w*4*32,
        transport_metadata_buffers=(n+p)*w*4*32+(n*n+2*n*p+depth*p*p)*8,
        logits_and_loss=n*260*4*4,
        allocator_runtime_reserve=2*1024**3)
    return dict(domain=domain,configuration=c,parts=parts,estimated_bytes=sum(parts.values()),
                scope='Conservative dense FP32 training estimate, not measured liveness guarantee; no division by world; oracle separate')
