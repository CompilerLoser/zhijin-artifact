import datetime,hashlib,json,os,subprocess,time
from pathlib import Path
import numpy as np
import torch
import torch.distributed as dist
from models.dsk_layer import ReferenceLayer,OLD
from models.dsk_row import RowLayer,LayerPlan
from scripts.layer_profile import calibrate
from dataclasses import asdict
from workloads.dsk.load import load_setting
from cfp.runtime.executor import ExecutionPlan
from cfp.configuration import research_wide
rank=int(os.environ['RANK']);world=int(os.environ['WORLD_SIZE']);local=int(os.environ['LOCAL_RANK'])
torch.cuda.set_device(local);dist.init_process_group('nccl',timeout=datetime.timedelta(seconds=180),device_id=torch.device('cuda',local))
torch.backends.cuda.matmul.allow_tf32=False
root=Path(__file__).resolve().parents[1];out=root/'runs'/('wide-layer-'+os.environ['SLURM_JOB_ID']);out.mkdir(exist_ok=True)
# Existing qualified reference research config; retain original compressed-RoPE YaRN.
c=json.load(open('/opt/cfp-workspace/qualification/deepseek-port-reference/metadata.json'))['configuration']
precision=os.environ.get('CFP_PRECISION','float32')
c=research_wide(c,precision);c.pop('kv_accumulation',None);dtype=getattr(torch,precision)
data=Path('/opt/cfp-workspace/data/intro_motivation_20261027/processed/deepseek')
settings=root/'workloads/dsk/settings.json'
measurement=[load_setting(settings,'measurement_default4096')]
calibration=[load_setting(settings,'calibration_default4096')]
batches=[[b['tokens'][b['offsets'][j]:b['offsets'][j+1]] for j in range(len(b['lengths']))] for b in measurement]
assert all(len(b['tokens'])<=8192 for b in measurement+calibration)
selected=[b['document_ids'] for b in measurement]
if rank==0:
    import shutil
    shutil.copy(root/'runs/wide-layer-1784806/plan.json',out/'plan.json')
dist.barrier();planning=json.load(open(out/'plan.json'))
chosen_plan=planning['selected']
key=lambda v:(v['query'],v['attention_compression'],v['indexer_compression'])
timed=list(dict.fromkeys([key(chosen_plan),('row','flat','flat'),('row','grouped','grouped')]))
rep=min((v for v in planning['candidates'] if v['query']=='replicated'),key=lambda v:v['estimated_ms'])
timed=list(dict.fromkeys(timed+[key(rep)]))
organizations=[('row','flat','flat'),('replicated','flat','flat')];timed=[]
results=[]
for query_strategy,attention_strategy,indexer_strategy in organizations:
    organization=attention_strategy
    lengths=[len(x) for x in batches[0]]
    model=RowLayer(c,lengths,'O',device='cuda').initialize(314)
    reference=ReferenceLayer(c,lengths,'O',device='cuda').initialize(314)
    opt=torch.optim.AdamW(model.parameters(),lr=1e-4);ropt=torch.optim.AdamW(reference.parameters(),lr=1e-4)
    checks=[];prepared=[];communication=[];routes=[]
    model.audit_routes=True;reference.audit_routes=True
    saved={}
    original_compress=reference.compress
    def captured(prefix,x,position):
        y,ends=original_compress(prefix,x,position);y.retain_grad();saved[prefix]=y
        return y,ends
    reference.compress=captured
    def check(a,b,name):
        assert a is not None and b is not None,name
        a=a.float();b=b.float()
        absolute=(a-b).abs().max().item();relative=(a-b).norm().item()/max(b.norm().item(),1e-12)
        assert torch.isfinite(a).all() and torch.isfinite(b).all(),name
        if precision=='float32':assert torch.allclose(a,b,rtol=1e-3,atol=2e-5),(name,absolute,relative)
        checks.append(dict(name=name,max_abs=absolute,relative_l2=relative))
    for batch,docs in enumerate(batches):
        lengths=[len(x) for x in docs];token_np=np.concatenate(docs)
        tokens=torch.tensor(token_np.astype(np.int64),device='cuda')
        starts=torch.zeros(len(tokens),device='cuda',dtype=torch.bool);starts[torch.tensor(np.cumsum([0]+lengths[:-1]),device='cuda')]=True
        torch.manual_seed(71+batch)
        # Real token IDs and boundaries; random layer-entry activations, no pretrained claim.
        full=(torch.randn(len(tokens),c['hc_mult'],c['width'],device='cuda')*.1).to(dtype)
        block=(len(tokens)+world-1)//world;lo=rank*block;hi=min(len(tokens),lo+block)
        x=full[lo:hi].clone().requires_grad_(True);rx=full.clone().requires_grad_(True)
        prepared.append((full[lo:hi].clone(),tokens[lo:hi].clone(),lengths,lo,len(tokens)))
        model.bind_lengths(lengths);reference.bind_lengths(lengths)
        plan=LayerPlan(query_strategy,attention_strategy,indexer_strategy,world)
        opt.zero_grad(set_to_none=True);ropt.zero_grad(set_to_none=True)
        y,kl=model.execute(x,tokens[lo:hi],lengths,plan);ry,rkl=reference(rx,tokens,starts)
        check(y,ry[lo:hi],'output');check(kl,rkl[lo:hi],'indexer-kl')
        sl=slice(lo,hi) if query_strategy=='row' else slice(None)
        routes.append(dict(topk_ordered_mismatch=int((model.topk_ids!=reference.topk_ids[sl]).any(1).sum()),topk_set_mismatch=int((model.topk_ids.sort(1).values!=reference.topk_ids[sl].sort(1).values).any(1).sum()),moe_mismatch=int((model.route_ids!=reference.route_ids[sl]).any(1).sum()),queries=len(model.topk_ids)))
        cot=torch.cos(torch.arange(ry.numel(),device='cuda').reshape_as(ry)*.037)
        loss=(y*cot[lo:hi]).sum()/ry.numel()+kl.sum()/len(tokens)
        rloss=(ry*cot).mean()+rkl.mean()
        records=[r for r,_ in model.row_record[-1]] if query_strategy=='row' else [v[0] for v in model.invocations]
        model.execute_backward(loss);rloss.backward()
        for rec,prefix in zip(records,['attention__compress__','attention__indexer__compress__']):
            from cfp.runtime.transport import gather_backward
            merged=gather_backward(rec.flat.grad,rec.row_ids)
            expected=saved[prefix].grad[rec.row_ids].float()
            check(merged,expected,prefix+'output-adjoint')
        all_recipes=[None]*world;dist.all_gather_object(all_recipes,model.communication)
        communication.append(all_recipes)
        check(x.grad,rx.grad[lo:hi],'input-gradient')
        for name,p in model.p.items():
            check(p.grad,reference.p[name].grad,name+'-gradient')
            if name.endswith('compress__bias'):
                g=p.grad;rg=reference.p[name].grad;eps=opt.param_groups[0]['eps']
                checks[-1].update(below_epsilon=int((rg.abs()<eps).sum()),sign_mismatch=int((g.sign()!=rg.sign()).sum()),elements=g.numel(),ref_norm=float(rg.norm()),epsilon=eps,relative_adam_direction=float(((g/(g.abs()+eps))-(rg/(rg.abs()+eps))).norm()/((rg/(rg.abs()+eps)).norm())))
        opt.step();ropt.step()
        for name,p in model.p.items():check(p,reference.p[name],name+'-update')
    model.audit_routes=False;reference.audit_routes=False
    windows=[]
    if (query_strategy,attention_strategy,indexer_strategy) in timed:
        def step(index):
            value,tok,lengths,lo,total=prepared[index%len(prepared)]
            x=value.detach().requires_grad_(True);opt.zero_grad(set_to_none=True)
            y,kl=model.execute(x,tok,lengths,plan)
            coords=torch.arange(lo*c['hc_mult']*c['width'],(lo+len(x))*c['hc_mult']*c['width'],device='cuda').reshape_as(y)
            loss=(y*torch.cos(coords*.037)).sum()/(total*c['hc_mult']*c['width'])+kl.sum()/total
            model.execute_backward(loss);opt.step()
        for repeat in range(2):
            for j in range(2):step(j)
            dist.barrier();torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();start=time.perf_counter()
            for j in range(4):step(j)
            torch.cuda.synchronize();ms=torch.tensor((time.perf_counter()-start)*1000/4,device='cuda');dist.all_reduce(ms,op=dist.ReduceOp.MAX);windows.append(ms.item())
    results.append(dict(plan=asdict(plan),communication=communication,routes=routes,checks=checks,parameters_checked=len(model.p),batches=[[len(x) for x in b] for b in batches],windows_ms=windows,
        peak_allocated_bytes=torch.cuda.max_memory_allocated(),peak_reserved_bytes=torch.cuda.max_memory_reserved()))

(out/f'rank{rank}.json').write_text(json.dumps(dict(results=results),indent=2))
if rank==0:
    record=dict(status='PASS' if precision=='float32' else 'DIAGNOSTIC',job=os.environ['SLURM_JOB_ID'],world=world,config=c,selected=planning['selected'],query_strategy='jointly selected',results=results,
        data=dict(split='measurement',document_ids=selected,settings=['measurement_default4096'],token_hashes=[b['selected_tokens_sha256'] for b in measurement]),
        source_hashes={n:hashlib.sha256((OLD/n).read_bytes()).hexdigest() for n in ['deepseek_torch.py','deepseek_layer_spec.py','deepseek_grouped_mlp.py']},
        scope='Complete CSA decoder layer forward/backward/AdamW, both mHC paths, local+compressed attention, learned indexer/top-k/KL, hash-routed MoE. External row-to-row boundaries, actual window halo and compressed KV exchanges. No pretrained weights.',
        limitations='Supported DSK layer adapter; three real layout decisions with fixed row boundaries. FP32 masters/AdamW; activation precision in config; E8/top2 research shape; approximate costs and short timing windows. No arbitrary model capture or production claim.')
    (out/'result.json').write_text(json.dumps(record,indent=2));print(json.dumps({k:record[k] for k in ['status','job','world','scope']}),flush=True)
dist.destroy_process_group()
