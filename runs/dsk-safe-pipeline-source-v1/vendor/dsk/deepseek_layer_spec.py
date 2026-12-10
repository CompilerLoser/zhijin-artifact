"""Layer-only V4 parameter shapes and fixed initialization, independent of a runtime."""
import math
import numpy as np


def parameter_specs(c, program='O'):
    h,d,q,heads=c['width'],c['head_dim'],c['query_rank'],c['heads']
    groups,rank=c['output_groups'],c['output_rank']
    specs={}
    def add(name,shape,fill=None):specs[name]=(tuple(shape),fill)
    for name in ('attn_norm','ffn_norm'):add(name,(h,),1.)
    for branch in ('hc_attn','hc_ffn'):
        hc=c['hc_mult'];count=(2+hc)*hc
        base=np.zeros(count,np.float32);base[2*hc:]=(4*np.eye(hc)).reshape(-1)
        add(branch+'__fn',(hc*h,count));add(branch+'__base',(count,),base)
        add(branch+'__scale',(3,),.01)
    prefix='attention__'
    for name,shape,fill in [('q_down',(h,q),None),('q_norm',(q,),1.),
        ('q_up',(q,heads*d),None),('window_kv',(h,d),None),('window_norm',(d,),1.),
        ('sink',(heads,),0.),('out_a',(groups,heads//groups*d,rank),None),
        ('out_b',(groups*rank,h),None)]:add(prefix+name,shape,fill)
    def compressor(prefix,dim):
        add(prefix+'kv',(h,2*dim));add(prefix+'gate',(h,2*dim))
        add(prefix+'bias',(4,2*dim),0.);add(prefix+'norm',(dim,),1.)
    compressor(prefix+'compress__',d)
    if program!='N_sel':
        add(prefix+'indexer__q_up',(q,c['index_heads']*c['index_dim']))
        add(prefix+'indexer__weights',(h,c['index_heads']))
        compressor(prefix+'indexer__compress__',c['index_dim'])
    add('moe__gate',(h,c['experts']))
    for branch,batch in [('experts',(c['experts'],)),('shared',())]:
        for name,shape in [('gate',(h,c['expert_width'])),('up',(h,c['expert_width'])),
                           ('down',(c['expert_width'],h))]:add('moe__'+branch+'__'+name,(*batch,*shape))
    return specs


def initialize(c,seed=1234,program='O'):
    return dict(initialized_parameters(c,seed,program))


def initialized_parameters(c,seed=1234,program='O'):
    rng=np.random.default_rng(seed)
    # Generate the same common values in all variants, including when N_sel
    # omits the indexer. This fixes state without loading an entire model.
    for name,(shape,fill) in sorted(parameter_specs(c,'O').items()):
        if fill is None:
            value=rng.standard_normal(shape,dtype=np.float32)
            value*=np.float32(.02)
        else:value=np.broadcast_to(np.asarray(fill,np.float32),shape).copy()
        if program!='N_sel' or not name.startswith('attention__indexer__'):
            yield name,value


def diagnostic_config(official):
    c=dict(official)
    c.update(vocab_size=128,width=32,ratios=[0,0,4,128],heads=4,head_dim=16,
        query_rank=16,index_heads=4,index_dim=8,rope_dim=8,output_groups=2,
        output_rank=16,window=8,top_k=2,expert_width=64,experts=256,
        active_experts=6,hc_mult=4,hc_sinkhorn_iters=20)
    return c


def nested(params):
    result={}
    for name,value in params.items():
        parts=name.split('__');item=result
        for part in parts[:-1]:item=item.setdefault(part,{})
        item[parts[-1]]=value
    return result


def hash_table(c):
    rng=np.random.default_rng(c['hash_seed'])
    strides=np.asarray([i for i in range(1,c['experts']) if math.gcd(i,c['experts'])==1] or [1])
    shape=(c['hash_layers'],c['vocab_size'],1)
    offset=rng.integers(0,c['experts'],shape);stride=rng.choice(strides,shape)
    return ((offset+stride*np.arange(c['active_experts']))%c['experts'])[2].astype(np.int64)


def rotary_frequency(c):
    dim,theta=c['rope_dim'],c['compress_rope_theta']
    frequency=theta**(-np.arange(0,dim,2,dtype=np.float32)/dim)
    if c['original_seq_len']:
        def correction(rotations):
            return dim*math.log(c['original_seq_len']/(rotations*2*math.pi))/(2*math.log(theta))
        low=max(math.floor(correction(c['beta_fast'])),0)
        high=min(math.ceil(correction(c['beta_slow'])),dim-1)
        if low==high:high+=.001
        smooth=1-np.clip((np.arange(dim//2)-low)/(high-low),0,1)
        frequency=frequency/c['rope_factor']*(1-smooth)+frequency*smooth
    return frequency.astype(np.float32)
