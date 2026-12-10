import os,sys,time,json
from pathlib import Path
import numpy as np
import torch
from profile_summary import save_profile
R=Path('/opt/cfp-workspace')
sys.path.insert(0,str(R/'src/cfp_next/prototype/experiments/layer_bench_20261028'))
sys.path.insert(0,str(R/'src/cfp_next/experment'))
from deepseek_autoparallel import DeepSeekAutoParallelLayer as Layer
from deepseek_layer_spec import hash_table
from workloads.dsk.load import load_setting
torch.cuda.set_device(0);torch.backends.cuda.matmul.allow_tf32=False
setting=load_setting(R/'src/cfp_next/experment/workloads/dsk/settings.json','measurement_default4096')
lengths=setting['lengths'].tolist();n=len(setting['tokens'])
c=json.loads((R/'qualification/deepseek-port-reference/metadata.json').read_text())['configuration']
c.update(experts=8,active_experts=2,vocab_size=129280,compute_dtype='float32')
capacity=int(np.bincount(hash_table(c)[setting['tokens']].reshape(-1),minlength=8).max())
m=Layer(c,lengths,'O',capacity=capacity,device='cuda').initialize(314)
opt=torch.optim.AdamW(m.parameters(),lr=1e-4,betas=(.9,.999),eps=1e-8,weight_decay=.01,foreach=False)
torch.manual_seed(71);base=torch.randn(n,c['hc_mult'],c['width'],device='cuda')*.1
off=np.r_[0,np.cumsum(lengths)]
rev=np.concatenate([np.arange(off[i],off[i+1]) for i in range(len(lengths)-1,-1,-1)])
batches=[(lengths,setting['tokens'],base),(list(reversed(lengths)),setting['tokens'][rev],base[torch.tensor(rev,device='cuda')])]
def step(batch):
    lens,tokens,source=batch
    with torch.profiler.record_function('step/inputs'):
        opt.zero_grad(set_to_none=True)
        x=source.clone().requires_grad_()
        t=torch.tensor(tokens.astype(np.int64),device='cuda')
        starts=torch.tensor(np.isin(np.arange(n),np.cumsum([0]+lens[:-1])),device='cuda')
    with torch.profiler.record_function('step/forward'):
        y,kl,overflow=m(x,t,starts)
        loss=y.square().sum()/(n*c['hc_mult']*c['width'])+kl.sum()/n
    with torch.profiler.record_function('step/backward'):loss.backward()
    with torch.profiler.record_function('step/optimizer'):opt.step()
    return overflow
start=time.perf_counter()
for b in batches:assert step(b).item()==0
torch.cuda.synchronize();warm=time.perf_counter()-start
timings=[]
for w in range(3):
    torch.cuda.synchronize();start=time.perf_counter()
    for b in batches:step(b)
    torch.cuda.synchronize();timings.append((time.perf_counter()-start)*1000/2)
with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA],record_shapes=True) as prof:
    step(batches[0]);torch.cuda.synchronize()
save_profile(prof,'profile.json')
Path('result.json').write_text(json.dumps(dict(mode='direct_eager_pytorch_1gpu',global_tokens=n,lengths=lengths,capacity=capacity,configuration=c,step_ms=timings,warmup_seconds=warm,scope='same 3896 global tokens, same padded MoE math, FP32 AdamW foreach=False, identical data/metadata preparation; no distributed runtime; eager kernels, AP separately compiled'),indent=2))
print('DIRECT_PASS',timings,flush=True)
