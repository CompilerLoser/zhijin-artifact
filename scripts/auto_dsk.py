"""M2 compression-subgraph closed loop: source analysis -> MILP -> heldout execution."""
import copy,datetime,hashlib,json,os,subprocess,time
from dataclasses import asdict
from pathlib import Path
import numpy as np
import torch
import torch.distributed as dist
from models.dsk_compress import Compressor,metadata
from cfp.runtime.transport import owner,fetch,fetch_backward,gather_output,gather_backward,fetch_indexed,indexed_backward
from cfp.runtime.joint import JointPlan,forward,consumer_vjp,backward

rank=int(os.environ['RANK']);world=int(os.environ['WORLD_SIZE']);local=int(os.environ['LOCAL_RANK'])
torch.cuda.set_device(local);dist.init_process_group('nccl',timeout=datetime.timedelta(seconds=120),device_id=torch.device('cuda',local))
torch.backends.cuda.matmul.allow_tf32=False
torch.manual_seed(91);model=Compressor(32,16)
root=Path(__file__).resolve().parents[1];out=root/'runs'/('auto-'+os.environ['SLURM_JOB_ID']);out.mkdir(exist_ok=True)

def measure(fn):
    fn();dist.barrier();torch.cuda.synchronize();t=time.perf_counter()
    for _ in range(4):fn()
    torch.cuda.synchronize();ms=(time.perf_counter()-t)*1000/4
    value=torch.tensor(ms,device='cuda');dist.all_reduce(value,op=dist.ReduceOp.MAX)
    return value.item()

profile={}
for family in ['source','replicated','row','compute','consumer']:
    points=[]
    for n in ([0,2048] if family=='source' else [64,512]):
        if family=='source':
            total=max(64,n);block=(total+world-1)//world
            src=torch.randn(block,32,device='cuda');ids=torch.arange(n,device='cuda')
            def fn():
                v,r=fetch(src,ids,total);fetch_backward(torch.ones_like(v),r)
            rows=n-n//world
        elif family=='replicated':
            ids=torch.arange(n,device='cuda');local_ids=ids[owner(ids,n,world)==rank];src=torch.randn(len(local_ids),16,device='cuda')
            def fn():
                flat=gather_output(src,local_ids,n);gather_backward(torch.ones_like(flat)/world,local_ids)
            rows=n
        elif family=='row':
            ids=torch.arange(n,device='cuda');mapping=(owner(ids,n,world)+1)%world
            local_ids=ids[mapping==rank];targets=ids[owner(ids,n,world)==rank];src=torch.randn(len(local_ids),16,device='cuda')
            def fn():
                flat,r=fetch_indexed(src,local_ids,targets,mapping);indexed_backward(torch.ones_like(flat),r)
            rows=(n+world-1)//world
        elif family=='compute':
            pos,ends,ids,mask=metadata([n*4],'cuda');src=torch.randn(n*4,32,device='cuda',requires_grad=True)
            def fn():
                y=model(src,ids,mask,pos[ends]);torch.autograd.grad(y,(src,*model.parameters()),torch.ones_like(y))
            rows=n
        else:
            src=torch.randn(n,16,device='cuda',requires_grad=True)
            def fn():torch.autograd.grad(src.square().sum(),src)
            rows=n
        points.append(dict(rows=rows,ms=measure(fn)))
    profile[family]=points

data=Path('/opt/cfp-workspace/data/intro_motivation_20261027/processed/deepseek')
def load(split,count):
    with np.load(data/(split+'.npz')) as z:
        offsets=z['offsets'];tokens=z['tokens']
        chosen=[i for i in range(len(offsets)-1) if 4<=offsets[i+1]-offsets[i]<=1024][:count]
        pieces=[tokens[offsets[i]:offsets[i+1]] for i in chosen]
    return chosen,pieces
_,cal=load('calibration',8)
request=dict(source=str(root/'models/dsk_compress.py'),world=world,width=32,dim=16,
    samples=[[len(x) for x in cal[:4]],[len(x) for x in cal[4:8]]],profile=profile,
    domain=dict(max_tokens=8192,max_documents=64,runtime_reserve_bytes=2*1024**3,budget_bytes=3*1024**3))
if rank==0:
    (out/'request.json').write_text(json.dumps(request,indent=2))
    subprocess.run(['/opt/cfp-workspace/envs/cfp-reference/bin/python','-m','cfp.planner',str(out/'request.json'),str(out/'plan.json')],check=True,cwd=root)
dist.barrier()
planning=json.loads((out/'plan.json').read_text());selected=planning['selected']
# At most three GPU plans: selected, opposite grouping with row consumers,
# and mixed consumers to exercise independent choices and shared conversion exits.
candidates=[(selected['organization'],tuple(selected['consumers'])),('grouped' if selected['organization']=='flat' else 'flat',('row','row')),('grouped',('row','replicated'))]
candidates=list(dict.fromkeys(candidates))
chosen,pieces=load('measurement',7)
batches=[pieces[:3],pieces[3:7]]
results=[]
for org,consumers in candidates:
    plan=JointPlan(org,consumers,world,tuple(planning['relation']['offset']))
    torch.manual_seed(217);model=Compressor(32,16);ref=copy.deepcopy(model)
    opt=torch.optim.AdamW(model.parameters(),lr=1e-3);ropt=torch.optim.AdamW(ref.parameters(),lr=1e-3)
    errors=[]
    def check(a,b,name):
        absolute=(a-b).abs().max().item() if a.numel() else 0.
        relative=(a-b).norm().item()/max(b.norm().item(),1e-12)
        assert torch.allclose(a,b,rtol=3e-4,atol=3e-5),(name,absolute,relative)
        errors.append(dict(name=name,absolute=absolute,relative=relative))
    prepared=[]
    for docs in batches:
        lengths=[len(x) for x in docs];tokens=np.concatenate(docs);n=len(tokens)
        assert n<=8192 and len(lengths)<=64
        tok=torch.tensor(tokens.astype(np.int64),device='cuda')
        full=torch.sin(tok[:,None].float()*.001+torch.arange(32,device='cuda')[None]*.17)
        block=(n+world-1)//world;lo=rank*block;hi=min(n,lo+block);source=full[lo:hi].contiguous()
        opt.zero_grad(set_to_none=True);ropt.zero_grad(set_to_none=True)
        record=forward(plan,model,source,lengths);grad,loss=consumer_vjp(plan,record);dx=backward(plan,record,model,grad)
        rx=full.detach().requires_grad_(True);ry=ref.reference(rx,lengths)
        cot=torch.cos(torch.arange(ry.numel(),device='cuda').reshape_as(ry)*.37)
        (.5*(ry*cot).sum()+.25*ry.square().sum()).backward()
        for interface,(flat,ids,tr) in record.converted.items():check(flat,ry[ids],interface+'-forward')
        check(dx,rx.grad[lo:hi],'input-gradient')
        for (name,p),rp in zip(model.named_parameters(),ref.parameters()):check(p.grad,rp.grad,name+'-gradient')
        opt.step();ropt.step()
        for (name,p),rp in zip(model.named_parameters(),ref.parameters()):check(p,rp,name+'-update')
        prepared.append((source,lengths))
    windows=[]
    # Three short windows for ranking diagnostics; no adaptation to measurement data.
    for repeat in range(3):
        for i in range(2):
            source,lengths=prepared[i];opt.zero_grad(set_to_none=True)
            rec=forward(plan,model,source,lengths);grad,_=consumer_vjp(plan,rec);backward(plan,rec,model,grad);opt.step()
        dist.barrier();torch.cuda.synchronize();t=time.perf_counter()
        for i in range(8):
            source,lengths=prepared[i%2];opt.zero_grad(set_to_none=True)
            rec=forward(plan,model,source,lengths);grad,_=consumer_vjp(plan,rec);backward(plan,rec,model,grad);opt.step()
        torch.cuda.synchronize();v=torch.tensor((time.perf_counter()-t)*1000/8,device='cuda');dist.all_reduce(v,op=dist.ReduceOp.MAX);windows.append(v.item())
    results.append(dict(plan=asdict(plan),errors=errors,windows_ms=windows,shared_conversions=len(set(consumers)),
        source='measurement split, complete real documents',lengths=[[len(x) for x in docs] for docs in batches]))
if rank==0:
    result=dict(status='PASS',job=os.environ['SLURM_JOB_ID'],world=world,selected=selected,results=results,
        heldout_document_indices=chosen,scope='automatic compression-subgraph only; fixed source row sharding; no complete decoder yet',
        communication='replicated exit backward is full-flat all_reduce; grouped-row exit uses saved variable-length reverse exchange',
        memory='conservative managed-tensor sum plus 2GiB reserve; no universal external-runtime memory guarantee')
    (out/'result.json').write_text(json.dumps(result,indent=2));print(json.dumps({k:result[k] for k in ['status','job','world','selected','scope']}),flush=True)
dist.destroy_process_group()
