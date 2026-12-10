"""Bounded FP32 local-math / bucket diagnostic; no performance claim."""
import os,json,time,datetime,hashlib,copy
from pathlib import Path
import numpy as np
import torch
import torch.distributed as dist
from models.dsk_row import RowLayer,LayerPlan
from models.dsk_layer import ReferenceLayer
from cfp.configuration import research_wide
from workloads.dsk.load import load_setting
ROOT=Path('/opt/cfp-workspace/src/cfp_next/experment')
def setup(prefix):
    rank=int(os.environ['RANK']);world=int(os.environ['WORLD_SIZE']);local=int(os.environ['LOCAL_RANK'])
    os.environ['TORCHINDUCTOR_CACHE_DIR']=f'/opt/cfp-workspace/cache/cfp-next-inputs-20261210/dsk-{os.environ["SLURM_JOB_ID"]}/{rank}'
    os.environ['TRITON_CACHE_DIR']=os.environ['TORCHINDUCTOR_CACHE_DIR']+'/triton'
    torch.cuda.set_device(local);torch.backends.cuda.matmul.allow_tf32=False
    dist.init_process_group('nccl',timeout=datetime.timedelta(seconds=600),device_id=torch.device('cuda',local))
    c=research_wide(json.load(open('/opt/cfp-workspace/qualification/deepseek-port-reference/metadata.json'))['configuration'],'float32')
    out=ROOT/'runs'/f'{prefix}-{os.environ["SLURM_JOB_ID"]}';out.mkdir(exist_ok=True)
    return rank,world,c,out

def compare(a,b,name,checks):
    assert a is not None and b is not None,name
    a=a.detach().float();b=b.detach().float();err=a-b
    r=dict(name=name,max_abs=err.abs().max().item(),relative_l2=err.norm().item()/max(b.norm().item(),1e-12),reference_norm=b.norm().item(),passed=bool(torch.isfinite(a).all() and torch.allclose(a,b,atol=2e-5,rtol=1e-3)))
    checks.append(r)

def counters():
    from torch._dynamo.utils import counters as cs
    return {k:dict(cs[k]) for k in ['stats','aot_autograd','graph_break']}

def maximum_ms(start):
    torch.cuda.synchronize();v=torch.tensor((time.perf_counter()-start)*1000,device='cuda');dist.all_reduce(v,op=dist.ReduceOp.MAX);return v.item()

def run():
    rank,world,c,out=setup('dsk-local');compiled=os.environ.get('DSK_COMPILE','1')=='1'
    batches=[load_setting(ROOT/'workloads/dsk/settings.json',n+'_default4096') for n in ['measurement','calibration']]
    results=[]
    for org in ['flat','grouped']:
        model=RowLayer(c,batches[0]['lengths'].tolist(),'O',device='cuda').initialize(314).configure_local(compiled,'bucket')
        ref=ReferenceLayer(c,batches[0]['lengths'].tolist(),'O',device='cuda').initialize(314)
        opt=torch.optim.AdamW(model.parameters(),lr=1e-4,eps=1e-8);ropt=torch.optim.AdamW(ref.parameters(),lr=1e-4,eps=1e-8)
        checks=[];times=[];counts=[]
        for i,b in enumerate(batches):
            lengths=b['lengths'].tolist();n=sum(lengths);block=(n+world-1)//world;lo=rank*block;hi=min(n,lo+block)
            tokens=torch.tensor(b['tokens'].astype(np.int64),device='cuda');torch.manual_seed(71+i)
            full=torch.randn(n,c['hc_mult'],c['width'],device='cuda')*.1
            x=full[lo:hi].clone().requires_grad_();rx=full.clone().requires_grad_()
            starts=torch.zeros(n,device='cuda',dtype=torch.bool);starts[torch.tensor(np.cumsum([0]+lengths[:-1]),device='cuda')]=True
            ref.bind_lengths(lengths);plan=LayerPlan('row',org,org,world)
            opt.zero_grad(set_to_none=True);ropt.zero_grad(set_to_none=True)
            torch.cuda.synchronize();start=time.perf_counter()
            y,kl=model.execute(x,tokens[lo:hi],lengths,plan)
            cot=torch.cos(torch.arange(n*c['hc_mult']*c['width'],device='cuda').reshape_as(full)*.037)
            model.execute_backward((y*cot[lo:hi]).sum()/full.numel()+kl.sum()/n)
            times.append(maximum_ms(start));counts.append(counters())
            ry,rkl=ref(rx,tokens,starts);((ry*cot).mean()+rkl.mean()).backward()
            compare(y,ry[lo:hi],'output',checks);compare(x.grad,rx.grad[lo:hi],'input-grad',checks)
            for name,p in model.p.items():compare(p.grad,ref.p[name].grad,name+'-grad',checks)
            opt.step();ropt.step()
            for name,p in model.p.items():compare(p,ref.p[name],name+'-update',checks)
        state=copy.deepcopy(model.state_dict());optstate=copy.deepcopy(opt.state_dict())
        modes=[('compiled_bucket' if compiled else 'eager_bucket',compiled,'bucket')]
        if os.environ.get('DSK_BASELINE_TIMING','0')=='1':modes += [('eager_bucket',False,'bucket'),('eager_individual',False,'individual')]
        timing={}
        for label,compile_mode,grad_mode in modes:
            model.load_state_dict(state);opt.load_state_dict(copy.deepcopy(optstate));model.configure_local(compile_mode,grad_mode)
            windows=[]
            for j in range(7):
                opt.zero_grad(set_to_none=True);x=full[lo:hi].clone().requires_grad_();dist.barrier();torch.cuda.synchronize();start=time.perf_counter()
                y,kl=model.execute(x,tokens[lo:hi],lengths,plan);model.execute_backward((y*cot[lo:hi]).sum()/full.numel()+kl.sum()/n);opt.step()
                ms=maximum_ms(start)
                if j>=2:windows.append(ms)
            timing[label]=windows
        results.append(dict(org=org,checks=checks,first_two_forward_backward_ms=times,counters=counts,step_ms_by_mode=timing,communication=model.communication))
        del model,ref,opt,ropt
    data=dict(world=world,compiled=compiled,eps=1e-8,results=results,status='PASS' if all(x['passed'] for r in results for x in r['checks']) else 'FAIL',scope='local mHC pre/post compile only; both compression branches and communication eager')
    (out/f'rank{rank}.json').write_text(json.dumps(data,indent=2));all_status=[None]*world;dist.all_gather_object(all_status,data['status'])
    if rank==0:print(out,all_status,flush=True)
    dist.destroy_process_group()
if __name__=='__main__':run()
