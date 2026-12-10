import os,json,datetime,hashlib,time
from pathlib import Path
from dataclasses import asdict
import numpy as np
import torch
import torch.distributed as dist
from models.hnet_reference import HNetCore
from models.hnet_distributed import DistributedHNet,HNetPlan
from cfp.hnet_analysis import derive
from workloads.hnet.load import source,document
rank=int(os.environ['RANK']);world=int(os.environ['WORLD_SIZE']);local=int(os.environ['LOCAL_RANK'])
torch.cuda.set_device(local);dist.init_process_group('nccl',timeout=datetime.timedelta(seconds=180),device_id=torch.device('cuda',local))
torch.backends.cuda.matmul.allow_tf32=False
torch.set_num_threads(1)
root=Path(__file__).resolve().parents[1];out=root/'runs'/('hnet-core-'+os.environ['SLURM_JOB_ID']);out.mkdir(exist_ok=True)
# A labeled short-complete-document subset, not the default distribution.
manifest,z,table=source('measurement');short=[]
for i in range(min(128,len(z['offsets'])-1)):
    b=document(z,table,i,manifest['eos_token_id'])
    if 8<=len(b)<=4096:short.append((i,b))
assert len(short)>=2
short=sorted(short,key=lambda v:len(v[1]))[:2]
lengths=[len(b) for _,b in short];raw=b''.join(b for _,b in short)
byte_ids=torch.tensor(list(raw),device='cuda').float()
n=sum(lengths);block=(n+world-1)//world;lo=rank*block;hi=min(n,lo+block)
results=[];planning=None
organizations=[('replicated','replicated'),('grouped','grouped'),('grouped','replicated'),('replicated','grouped')]
if os.environ.get('CFP_AUTO_HNET')=='1':
    from scripts.hnet_profile import select_plan
    started=time.perf_counter();planning=select_plan(root,out,world);planning['calibration_seconds']=time.perf_counter()-started
    if rank==0:(out/'plan.json').write_text(json.dumps(planning,indent=2))
    assert n<=planning['domain']['max_tokens'] and len(lengths)<=planning['domain']['max_documents']
    chosen=planning['selected'];organizations=[(chosen['organization'],chosen['ema_organization'])]
for organization,ema_organization in organizations:
    torch.manual_seed(710);model=DistributedHNet().cuda()
    reference=HNetCore().cuda();reference.load_state_dict(model.state_dict())
    opt=torch.optim.AdamW(model.parameters(),lr=1e-4);ropt=torch.optim.AdamW(reference.parameters(),lr=1e-4)
    plan=HNetPlan(organization,world,ema_organization);calls=[]
    for invocation in range(2):
        freq=torch.arange(1,17,device='cuda').float()
        full=(torch.sin((byte_ids[:,None]+1)*freq[None,:]*(.13+invocation*.017))+.2*torch.cos((byte_ids[:,None]+1)*freq[None,:]*.071))
        x=full[lo:hi].clone().requires_grad_(True);rx=full.clone().requires_grad_(True)
        opt.zero_grad(set_to_none=True);ropt.zero_grad(set_to_none=True)
        a=model.execute(x,lengths,plan,invocation);b=reference(rx,lengths)
        errors=[]
        def check(u,v,name):
            assert u is not None and v is not None,name
            e=(u-v).abs().max().item();rel=(u-v).norm().item()/max(v.norm().item(),1e-12)
            assert torch.isfinite(u).all(),name
            errors.append(dict(name=name,max_abs=e,relative_l2=rel))
            torch.testing.assert_close(u,v,rtol=2e-4,atol=2e-5,msg=name)
        check(a['output'],b['output'][lo:hi],'output');check(a['boundary_prob'],b['boundary_prob'][lo:hi],'router-probability')
        assert torch.equal(a['boundary_mask'],b['boundary_mask'][lo:hi])
        aux=a['aux_loss'].detach().clone();dist.all_reduce(aux);check(aux,b['aux_loss'],'global-aux')
        cot=torch.cos(torch.arange(n*16,device='cuda').reshape(n,16)*.037)
        task=(a['output']*cot[lo:hi]).sum()/(n*16)
        loss=task+.01*a['aux_loss'];rloss=(b['output']*cot).mean()+.01*b['aux_loss']
        # Router receives task gradient through STE and EMA probabilities, not just aux.
        task_router=torch.autograd.grad(task,(model.q_proj_layer.weight,model.k_proj_layer.weight),retain_graph=True)
        model.execute_backward(loss);rloss.backward()
        check(x.grad,rx.grad[lo:hi],'input-gradient')
        refp=dict(reference.named_parameters())
        for name,p in model.named_parameters():check(p.grad,refp[name].grad,name+'-gradient')
        router_norms=[float(model.q_proj_layer.weight.grad.norm()),float(model.k_proj_layer.weight.grad.norm())]
        assert min(router_norms)>0
        opt.step();ropt.step()
        for name,p in model.named_parameters():check(p,refp[name],name+'-AdamW')
        allcomm=[None]*world;dist.all_gather_object(allcomm,model.communication)
        calls.append(dict(invocation=invocation,counts=a['selected_counts'],communication=allcomm,errors=errors,
            router_gradient_norms=router_norms,local_task_STE_router_norms=[float(g.norm()) for g in task_router]))
    assert calls[0]['counts']!=calls[1]['counts']
    assert calls[0]['communication'][0]['membership_checksum']!=calls[1]['communication'][0]['membership_checksum']
    results.append(dict(plan=asdict(plan),calls=calls))
(out/f'rank{rank}.json').write_text(json.dumps(results,indent=2))
if rank==0:
    result=dict(status='PASS',planning=planning,world=world,job=os.environ['SLURM_JOB_ID'],results=results,analysis=derive(),
        source=dict(split='measurement',indices=[i for i,_ in short],lengths=lengths,byte_sha256=hashlib.sha256(raw).hexdigest(),selection='two shortest complete documents of length8..4096 among first128; controlled short subset'),
        scope='FP32 H-Net Router/Select/causal latent attention/EMA/Restore/residual; no outer Mamba or complete LM',
        checks='two consecutive changing-membership calls with persistent AdamW; full output/input/all parameter gradients; global auxiliary; empty document-owner ranks supply inputs',
        source_sha256={str(f):hashlib.sha256((root/f).read_bytes()).hexdigest() for f in ['models/hnet_reference.py','models/hnet_distributed.py','cfp/hnet_analysis.py','scripts/check_hnet_distributed.py','cfp/hnet_planner.py','scripts/hnet_profile.py']})
    (out/'result.json').write_text(json.dumps(result,indent=2));print(json.dumps(dict(status='PASS',job=os.environ['SLURM_JOB_ID'],lengths=lengths)),flush=True)
dist.destroy_process_group()
