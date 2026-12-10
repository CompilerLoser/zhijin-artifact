import copy, datetime, hashlib, json, os, time
from dataclasses import asdict
from pathlib import Path
import numpy as np
import torch
import torch.distributed as dist
from models.dsk_compress import Compressor
from cfp.runtime.executor import ExecutionPlan, forward, backward

rank=int(os.environ['RANK']); world=int(os.environ['WORLD_SIZE'])
torch.cuda.set_device(int(os.environ['LOCAL_RANK']))
dist.init_process_group('nccl',timeout=datetime.timedelta(seconds=120),device_id=torch.device('cuda',int(os.environ['LOCAL_RANK'])))
torch.backends.cuda.matmul.allow_tf32=False
torch.manual_seed(123)
model=Compressor()
ref=copy.deepcopy(model)
root=Path(__file__).resolve().parents[1]
out=root/'runs'/('dsk-'+os.environ['SLURM_JOB_ID']); out.mkdir(exist_ok=True)
errors=[]; reports=[]

def error(a,b,label):
    delta=(a-b).abs().max().item() if a.numel() else 0.
    relative=(a-b).norm().item()/max(b.norm().item(),1e-12)
    errors.append((label,delta,relative))
    assert torch.allclose(a,b,rtol=3e-4,atol=3e-5),(label,delta,relative)

# Existing real tokenized documents; first four complete documents <=1024 tokens.
data=Path('/opt/cfp-workspace/data/intro_motivation_20261027/processed/deepseek')
with np.load(data/'calibration.npz') as z:
    offsets=z['offsets']; tokens=z['tokens']
    chosen=[i for i in range(len(offsets)-1) if 4<=offsets[i+1]-offsets[i]<=1024][:4]
    pieces=[tokens[offsets[i]:offsets[i+1]] for i in chosen]
real_lengths=[len(p) for p in pieces]
real_tokens=np.concatenate(pieces)
cases=[('example7+9',[7,9],None),('empty_supplier',[4,4],None),('real_documents',real_lengths,real_tokens),('changing_lengths',[11,5,19],None)]
for organization in ['flat','grouped']:
    plan=ExecutionPlan(organization,world)
    if rank==0: (out/(organization+'-plan.json')).write_text(json.dumps(asdict(plan),indent=2))
    pending=[]
    for ci,(label,lengths,tokens) in enumerate(cases):
        n=sum(lengths); block=(n+world-1)//world; lo=rank*block; hi=min(n,lo+block)
        torch.manual_seed(100+ci)
        full=torch.randn(n,32,device='cuda')
        if tokens is not None:
            # Fixed research embedding of real tokens; not pretrained activations.
            t=torch.tensor(tokens.astype(np.int64),device='cuda')
            full=torch.sin(t[:,None].float()*.001+torch.arange(32,device='cuda')[None]*.17)
        source=full[lo:hi].detach()
        torch.cuda.synchronize(); start=time.perf_counter()
        record=forward(plan,model,source,lengths,ci)
        reference_input=full.detach().requires_grad_(True)
        expected=ref.reference(reference_input,lengths)
        error(record.flat,expected,label+'-forward')
        # Two consumers share one converted tensor; their adjoints must sum.
        cot=torch.cos(torch.arange(record.flat.numel(),device='cuda').reshape_as(record.flat)*.37)
        objective=(.5*(record.flat*cot).sum()+.25*record.flat.square().sum())/world
        grad=torch.autograd.grad(objective,record.flat)[0]
        pending.append((record,grad,reference_input,expected,lo,hi,label,lengths,start,cot))
    # Multiple distinct forward records kept live, reverse in paired order.
    for record,grad,reference_input,expected,lo,hi,label,lengths,start,cot in reversed(pending):
        model.zero_grad(set_to_none=True); ref.zero_grad(set_to_none=True)
        dx=backward(record,model,grad)
        (.5*(expected*cot).sum()+.25*expected.square().sum()).backward()
        error(dx,reference_input.grad[lo:hi],label+'-input-grad')
        for (name,p),rp in zip(model.named_parameters(),ref.parameters()): error(p.grad,rp.grad,label+'-'+name+'-grad')
        r=record.transfer
        counts=torch.tensor([sum(r.send_counts),sum(r.recv_counts),len(record.row_ids),len(r.unique_ids)],device='cuda')
        all_counts=[torch.empty_like(counts) for _ in range(world)]; dist.all_gather(all_counts,counts)
        rows=[x.tolist() for x in all_counts]
        if world==2 and label=='example7+9': assert sum(x[0] for x in rows)==(4 if organization=='flat' else 1),rows
        if label=='empty_supplier' and organization=='grouped' and world==4:
            assert any(x[2]==0 and x[1]>0 for x in rows),rows
        reports.append(dict(case=label,organization=organization,lengths=lengths,rank_counts=rows,
            source_remote_rows=sum(x[0] for x in rows),valid_kv_remote_rows=len(expected)*(world-1),
            width=32,kv_dim=16,shared_conversion_consumers=2,invocation=record.invocation))
    # The final invocation's parameter gradients must also produce the same update.
    opt=torch.optim.AdamW(model.parameters(),lr=1e-3)
    ropt=torch.optim.AdamW(ref.parameters(),lr=1e-3)
    opt.step(); ropt.step()
    for (name,p),rp in zip(model.named_parameters(),ref.parameters()): error(p,rp,name+'-adamw')
max_error=max(x[1] for x in errors)
if rank==0:
    result=dict(status='PASS',world=world,job=os.environ['SLURM_JOB_ID'],cases=reports,errors=errors,
        max_abs_error=max_error,torch=torch.__version__,cuda=torch.version.cuda,nccl=torch.cuda.nccl.version(),
        data=dict(path=str(data/'calibration.npz'),document_indices=chosen,lengths=real_lengths,
            token_sha256=hashlib.sha256(real_tokens.tobytes()).hexdigest(),activation='fixed sine token embedding; not pretrained'),
        scope='DSK compression chain, FP32 research dims 32/16; no decoder or throughput claim')
    (out/'result.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(dict(status='PASS',world=world,job=os.environ['SLURM_JOB_ID'],max_abs_error=max_error,cases=reports)),flush=True)
dist.destroy_process_group()
