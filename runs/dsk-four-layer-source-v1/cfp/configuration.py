"""Configuration identity shared by execution, calibration and the small planner."""
import hashlib,json

def identity(configuration,world):
    return dict(configuration_sha256=hashlib.sha256(json.dumps(configuration,sort_keys=True).encode()).hexdigest(),world=world,
        compute_dtype=configuration['compute_dtype'],width=configuration['width'],head_dim=configuration['head_dim'],
        index_dim=configuration['index_dim'],input_row_width=configuration['hc_mult']*configuration['width'])

def research_wide(configuration,precision):
    c=dict(configuration)
    c["kv_accumulation"]="float32"
    c.update(width=128,head_dim=32,index_dim=16,heads=8,index_heads=8,query_rank=64,rope_dim=16,
        output_groups=2,output_rank=64,expert_width=256,experts=8,active_experts=2,vocab_size=129280,compute_dtype=precision)
    assert c['heads']%c['output_groups']==0 and c['rope_dim']<=min(c['head_dim'],c['index_dim'])
    return c
