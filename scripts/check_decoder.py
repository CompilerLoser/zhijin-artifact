import datetime,hashlib,json,os,subprocess,time
from pathlib import Path
import numpy as np
import torch
import torch.distributed as dist
from models.dsk_layer import ReferenceLayer,DistributedLayer,OLD
from cfp.runtime.executor import ExecutionPlan
rank=int(os.environ['RANK']);world=int(os.environ['WORLD_SIZE']);local=int(os.environ['LOCAL_RANK'])
torch.cuda.set_device(local);dist.init_process_group('nccl',timeout=datetime.timedelta(seconds=180),device_id=torch.device('cuda',local))
torch.backends.cuda.matmul.allow_tf32=False
root=Path(__file__).resolve().parents[1];out=root/'runs'/('decoder-'+os.environ['SLURM_JOB_ID']);out.mkdir(exist_ok=True)
# Existing qualified reference research config; retain original compressed-RoPE YaRN.
c=json.load(open('/opt/cfp-workspace/qualification/deepseek-port-reference/metadata.json'))['configuration']
c.update(experts=8,active_experts=2,vocab_size=129280)
data=Path('/opt/cfp-workspace/data/intro_motivation_20261027/processed/deepseek')
with np.load(data/'measurement.npz') as z:
    offsets=z['offsets'];token_data=z['tokens']
    selected=[i for i in range(len(offsets)-1) if 4<=offsets[i+1]-offsets[i]<=1024][:4]
    pieces=[token_data[offsets[i]:offsets[i+1]] for i in selected]
assert len(pieces)==4
batches=[pieces[:2],pieces[2:]]
# Compression-plan calibration inherited, decoder requires replicated compressed KV.
# Whole-decoder layout search remains pending; this is executable graph integration.
if rank==0:
    request=json.load(open(root/'runs/auto-1784654/request.json'))
    with np.load(data/'calibration.npz') as cal:
        lens=np.diff(cal['offsets']);short=[int(v) for v in lens if 4<=v<=1024][:4]
    request.update(world=world,num_consumers=1,required_interfaces=['replicated'],samples=[short[:2],short[2:]],calibration_world=4)
    (out/'request.json').write_text(json.dumps(request,indent=2))
    subprocess.run(['/opt/cfp-workspace/envs/cfp-reference/bin/python','-m','cfp.planner',str(out/'request.json'),str(out/'plan.json')],check=True,cwd=root)
dist.barrier();planning=json.load(open(out/'plan.json'))
# Compare selected and alternate compression placements; shared math on all ranks.
organizations=[planning['selected']['organization']]
organizations+=['grouped' if organizations[0]=='flat' else 'flat']
results=[]
for organization in organizations:
    lengths=[len(x) for x in batches[0]]
    model=DistributedLayer(c,lengths,'O',device='cuda').initialize(314)
    reference=ReferenceLayer(c,lengths,'O',device='cuda').initialize(314)
    opt=torch.optim.AdamW(model.parameters(),lr=1e-4);ropt=torch.optim.AdamW(reference.parameters(),lr=1e-4)
    checks=[]
    def check(a,b,name):
        assert a is not None and b is not None,name
        absolute=(a-b).abs().max().item();relative=(a-b).norm().item()/max(b.norm().item(),1e-12)
        assert torch.isfinite(a).all() and torch.isfinite(b).all(),name
        assert torch.allclose(a,b,rtol=1e-3,atol=2e-5),(name,absolute,relative)
        checks.append(dict(name=name,max_abs=absolute,relative_l2=relative))
    for batch,docs in enumerate(batches):
        lengths=[len(x) for x in docs];token_np=np.concatenate(docs)
        tokens=torch.tensor(token_np.astype(np.int64),device='cuda')
        starts=torch.zeros(len(tokens),device='cuda',dtype=torch.bool);starts[torch.tensor(np.cumsum([0]+lengths[:-1]),device='cuda')]=True
        torch.manual_seed(71+batch)
        # Real token IDs and boundaries; random layer-entry activations, no pretrained claim.
        full=torch.randn(len(tokens),c['hc_mult'],c['width'],device='cuda')*.1
        x=full.clone().requires_grad_(True);rx=full.clone().requires_grad_(True)
        model.bind_lengths(lengths);reference.bind_lengths(lengths)
        model.set_plan(ExecutionPlan(organization,world))
        opt.zero_grad(set_to_none=True);ropt.zero_grad(set_to_none=True)
        y,kl=model(x,tokens,starts);ry,rkl=reference(rx,tokens,starts)
        check(y,ry,'output');check(kl,rkl,'indexer-kl')
        cot=torch.cos(torch.arange(y.numel(),device='cuda').reshape_as(y)*.037)
        loss=(y*cot).mean()+kl.mean()
        rloss=(ry*cot).mean()+rkl.mean()
        model.paired_backward(loss/world,x);rloss.backward()
        check(x.grad,rx.grad,'input-gradient')
        for name,p in model.p.items():check(p.grad,reference.p[name].grad,name+'-gradient')
        opt.step();ropt.step()
        for name,p in model.p.items():check(p,reference.p[name],name+'-update')
    results.append(dict(organization=organization,checks=checks,parameters_checked=len(model.p),batches=[[len(x) for x in b] for b in batches]))
if rank==0:
    record=dict(status='PASS',job=os.environ['SLURM_JOB_ID'],world=world,config=c,selected=planning['selected'],results=results,
        data=dict(split='measurement',document_indices=selected),
        source_hashes={n:hashlib.sha256((OLD/n).read_bytes()).hexdigest() for n in ['deepseek_torch.py','deepseek_layer_spec.py','deepseek_grouped_mlp.py']},
        scope='Complete CSA decoder layer forward/backward/AdamW, both mHC paths, local+compressed attention, learned indexer/top-k/KL, hash-routed MoE. Non-compression compute replicated; not a performance plan. No pretrained weights.',
        limitations='Only compression placement automatically selected; whole-decoder candidates, query sharding and corresponding input/output traffic remain pending. FP32 research E8/top2.')
    (out/'result.json').write_text(json.dumps(record,indent=2));print(json.dumps({k:record[k] for k in ['status','job','world','scope']}),flush=True)
dist.destroy_process_group()
