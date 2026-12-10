import os,time,json,copy
from pathlib import Path
import numpy as np
import torch
from deepseek_autoparallel import DeepSeekAutoParallelLayer as Layer
from deepseek_layer_spec import hash_table
from config_adapter import config,identity,HERE
from load_snapshot import load_setting
from torch._dynamo.utils import counters
torch.cuda.set_device(0);torch.backends.cuda.matmul.allow_tf32=False
data=load_setting(HERE/'settings_snapshot.json','measurement_default4096')
lengths=data['lengths'].tolist();n=len(data['tokens'])
offsets=np.r_[0,np.cumsum(lengths)]
rev=np.concatenate([np.arange(offsets[i],offsets[i+1]) for i in range(len(lengths)-1,-1,-1)])
reports=[]
for name in ('small32','wide128'):
    c=config(name)
    capacity=int(np.bincount(hash_table(c)[data['tokens']].reshape(-1),minlength=8).max())
    ref=Layer(c,lengths,'O',capacity=capacity,device='cuda').initialize(314)
    m=Layer(c,lengths,'O',capacity=capacity,device='cuda').initialize(314)
    initial=copy.deepcopy(m.state_dict())
    compiled=torch.compile(m)
    make_opt=lambda v:torch.optim.AdamW(v.parameters(),lr=1e-4,betas=(.9,.999),eps=1e-8,weight_decay=.01,foreach=False)
    opt=make_opt(m);ropt=make_opt(ref)
    torch.manual_seed(71);base=torch.randn(n,c['hc_mult'],c['width'],device='cuda')*.1
    batches=[(lengths,data['tokens'],base),(list(reversed(lengths)),data['tokens'][rev],base[torch.tensor(rev,device='cuda')])]
    def inputs(batch):
        lens,tokens,source=batch
        return (source.clone().requires_grad_(),torch.tensor(tokens.astype(np.int64),device='cuda'),
                torch.tensor(np.isin(np.arange(n),np.cumsum([0]+lens[:-1])),device='cuda'))
    def run(fn,optimizer,batch):
        optimizer.zero_grad(set_to_none=True)
        x,t,s=inputs(batch);y,kl,overflow=fn(x,t,s)
        loss=y.square().sum()/y.numel()+kl.sum()/n
        loss.backward();optimizer.step()
        return x,y,kl,overflow
    def compare(a,b,label):
        if a is None:a=torch.zeros_like(b)
        if b is None:b=torch.zeros_like(a)
        d=(a-b);err=d.abs().max().item();rel=(d.norm()/b.norm().clamp_min(1e-12)).item()
        assert torch.allclose(a,b,rtol=1e-3,atol=2e-5),(name,label,err,rel)
        return dict(name=label,max_abs=err,relative=rel)
    checks=[];first=[]
    print('COMPILE',name,flush=True)
    for bi,batch in enumerate(batches):
        rx,ry,rkl,rov=run(ref,ropt,batch)
        begin=time.perf_counter();x,y,kl,ov=run(compiled,opt,batch);torch.cuda.synchronize()
        first.append(time.perf_counter()-begin)
        assert ov.item()==0 and rov.item()==0
        errs=[compare(y,ry,'output'),compare(kl,rkl,'kl'),compare(x.grad,rx.grad,'input_grad')]
        for pn,p in m.named_parameters():
            rp=dict(ref.named_parameters())[pn]
            errs.extend([compare(p.grad,rp.grad,'grad:'+pn),compare(p,rp,'updated:'+pn)])
        checks.append(dict(batch=bi,errors=errs,counters={k:dict(v) for k,v in counters.items()}))
        print('DIRECT_UPDATE_PASS',name,bi,flush=True)
        Path(name+'-progress.json').write_text(json.dumps(dict(configuration=c,configuration_sha256=identity(c),first_calls_seconds=first,checks=checks),indent=2,default=str))
    m.load_state_dict(initial);opt=make_opt(m)
    for b in batches:run(compiled,opt,b)
    times=[]
    for window in range(3):
        torch.cuda.synchronize();begin=time.perf_counter()
        for b in batches:run(compiled,opt,b)
        torch.cuda.synchronize();times.append((time.perf_counter()-begin)*1000/2)
    report=dict(mode='direct_torch_compile_1gpu',configuration=c,configuration_sha256=identity(c),global_tokens=n,lengths=lengths,
                capacity=capacity,checks=checks,first_calls_seconds=first,step_ms=times,
                scope='full batch; dynamic tokens/starts copies, clone, complete forward/backward, AdamW; disk load, batch permutation, capacity calculation and compilation excluded from steady windows',
                counters={k:dict(v) for k,v in counters.items()})
    Path(name+'-result.json').write_text(json.dumps(report,indent=2,default=str))
    reports.append(report)
    print('DIRECT_COMPILED_PASS',name,times,flush=True)
    del ref,m,compiled,opt,ropt,base,batches,initial
    torch.cuda.empty_cache()
Path('result.json').write_text(json.dumps(reports,indent=2,default=str))
