"""Random selected-activation fixture, not full H-Net activation/performance workload."""
import copy,json,os,time,hashlib
from pathlib import Path
import torch
import torch.distributed as dist
from torch.nn.attention import sdpa_kernel,SDPBackend
from models.hnet_latent_sharded import LatentStack,forward,paired_backward,parameter_sum,row_ids

def metric(a,b):
    a=a.detach();b=b.detach();e=(a-b).abs();tol=2e-5+5e-4*b.abs()
    return dict(passed=bool(torch.all(e<=tol)),abs=float(e.max()) if e.numel() else 0.,relative_l2=float((a-b).norm()/b.norm().clamp_min(1e-20)),violations=int((e>tol).sum()))

def run():
    torch.cuda.set_device(int(os.environ['LOCAL_RANK']));dist.init_process_group('nccl');torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    rank=dist.get_rank();world=dist.get_world_size();assert world==4
    root=Path('runs')/('hnet-latent-sharded-'+os.environ['SLURM_JOB_ID']);root.mkdir(exist_ok=True)
    fixtures=[[1642,1392,1575,1709],[1303,1297,1513,667],[7,5]];reports=[]
    for strategy in ('row','document'):
        torch.manual_seed(42019);model=LatentStack().cuda();serial=copy.deepcopy(model)
        assert len({p.data_ptr() for l in model.layers for p in l.parameters()})==sum(len(list(l.parameters())) for l in model.layers)
        opt=torch.optim.AdamW(model.parameters(),lr=.001,eps=1e-8,weight_decay=.01)
        refopt=torch.optim.AdamW(serial.parameters(),lr=.001,eps=1e-8,weight_decay=.01)
        for case,lengths in enumerate(fixtures):
            n=sum(lengths);torch.manual_seed(700+case)
            x=(torch.randn(n,128,device='cuda')*.2).requires_grad_(True)
            cot=torch.randn_like(x)/(n*128);ids=row_ids(n,x.device)
            opt.zero_grad(set_to_none=True);refopt.zero_grad(set_to_none=True)
            torch.cuda.reset_peak_memory_stats()
            with sdpa_kernel(SDPBackend.MATH):
                expected=serial(x,lengths);expected.backward(cot)
                actual,record=forward(model,x.detach()[ids],lengths,strategy)
                dx=paired_backward(record,cot[ids]);bucket=parameter_sum(model)
            errors=dict(output=metric(actual,expected[ids]),input_gradient=metric(dx,x.grad[ids]),
                        parameter_gradients={k:metric(p.grad,q.grad) for (k,p),q in zip(model.named_parameters(),serial.parameters())})
            opt.step();refopt.step()
            errors['updates']={k:metric(p,q) for (k,p),q in zip(model.named_parameters(),serial.parameters())}
            passed=all(v['passed'] for v in [errors['output'],errors['input_gradient'],*errors['parameter_gradients'].values(),*errors['updates'].values()])
            report=dict(strategy=strategy,case=case,lengths=lengths,local_rows=len(ids),passed=passed,errors=errors,bucket=bucket,
                        communication=record['stats'],peak_allocated_bytes=torch.cuda.max_memory_allocated(),vjp_order=list(range(5,-1,-1)) if strategy=='row' else 'whole document graph backward')
            reports.append(report)
            (root/f'rank{rank}.json').write_text(json.dumps(dict(status='RUNNING',reports=reports),indent=2))
            if rank==0:print(json.dumps(dict(strategy=strategy,case=case,passed=passed,output=errors['output'],dx=errors['input_gradient'],failed_gradients=[k for k,v in errors['parameter_gradients'].items() if not v['passed']],failed_updates=[k for k,v in errors['updates'].items() if not v['passed']])),flush=True)
            del expected,actual,record,x,dx,cot
        del model,serial,opt,refopt
    status='PASS' if all(r['passed'] for r in reports) else 'FAIL'
    source=Path(os.environ['HNET_LATENT_SOURCE'])
    provenance={str(p.relative_to(source)):hashlib.sha256(p.read_bytes()).hexdigest() for p in source.rglob('*.py')}
    result=dict(status=status,rank=rank,world=world,reports=reports,source_hashes=provenance,
                precision='float32',sdpa_policy='PyTorch MATH for both serial and distributed; TF32 off',atol=2e-5,rtol=5e-4,eps=1e-8,
                scope='Selected-count vectors from existing H-Net runs; reproducible random layer inputs, not real full-model activation or performance workload; no Router/Mamba/EMA',source=str(source))
    (root/f'rank{rank}.json').write_text(json.dumps(result,indent=2));statuses=[None]*world;dist.all_gather_object(statuses,status)
    if rank==0:print(str(root),statuses,flush=True)
    dist.destroy_process_group();assert all(s=='PASS' for s in statuses)
if __name__=='__main__':run()
