"""One bounded compiled two-layer LM / automatic row-core Plan check."""
import os,json,copy,time,subprocess,hashlib,socket
from pathlib import Path
import numpy as np
import torch
import torch.distributed as dist
from scripts.bench_dsk_local import setup,compare,counters,ROOT,maximum_ms
from scripts.check_dsk_lm import batches,official_head_check
from scripts.layer_profile import calibrate
from models.dsk_lm import DSKLM,serial_loss
from models.dsk_row import LayerPlan
from cfp.runtime.dsk_lm import forward,backward
from workloads.dsk.load import load_setting

def run():
    rank,world,c,out=setup('dsk-lm-stack');num_layers=int(os.environ.get('DSK_LAYERS','2'));compiled=os.environ.get('DSK_COMPILE','1')=='1'
    packs=batches();model=DSKLM(c,packs[0]['lengths'],True,num_layers=num_layers);ref=DSKLM(c,packs[0]['lengths'],num_layers=num_layers)
    assert len({p.data_ptr() for p in model.parameters()})==len(list(model.parameters()))
    for core in model.layers:core.configure_local(compiled,'none');core.audit_routes=True
    for core in ref.layers:core.audit_routes=True
    ref.audit_activations=True
    # Existing microprofile uses independent synthetic calibration shapes;
    # access-factor selection uses two disjoint complete documents, not tests.
    profile=calibrate(c,world)
    cal=load_setting(ROOT/'workloads/dsk/settings.json','calibration_controlled_short8192')
    cal_lengths=[int(cal['lengths'][i]) for i in [1,5]];cal_ids=[cal['document_ids'][i] for i in [1,5]]
    assert not set(cal_ids)&set(sum([b['document_ids'] for b in packs],[]))
    snapshot=Path(os.environ['DSK_SNAPSHOT'])
    if rank==0:
        req=dict(configuration=c,world=world,profile=profile,source=str(snapshot/'models/dsk_compress.py'),samples=[cal_lengths],calibration_document_ids=cal_ids,
                 parameter_elements=sum(p.numel() for p in model.layers[0].parameters()),domain=dict(max_tokens=4096,runtime_reserve_bytes=1024**3,budget_bytes=16*1024**3))
        (out/'request.json').write_text(json.dumps(req,indent=2))
        env=dict(os.environ);env['PYTHONPATH']=str(snapshot)+':'+str(ROOT)
        subprocess.run(['/opt/cfp-workspace/envs/cfp-reference/bin/python',str(snapshot/'scripts/check_dsk_lm_plan.py'),str(out/'request.json'),str(out/'plan.json')],env=env,check=True)
    dist.barrier();planning=json.load(open(out/'plan.json'));plan=LayerPlan(**planning['selected']);assert plan.query=='row' and plan.world==world
    opt=torch.optim.AdamW(model.parameters(),lr=1e-4,eps=1e-8);ropt=torch.optim.AdamW(ref.parameters(),lr=1e-4,eps=1e-8)
    checks=[];official_head_check(model,checks);details=[]
    for batch,b in enumerate(packs):
        lengths=b['lengths'];n=sum(lengths);block=(n+world-1)//world;lo=rank*block;hi=min(n,lo+block)
        tokens=torch.tensor(b['tokens'].astype(np.int64),device='cuda')
        opt.zero_grad(set_to_none=True);ropt.zero_grad(set_to_none=True);torch.cuda.reset_peak_memory_stats()
        dist.barrier();torch.cuda.synchronize();start=time.perf_counter()
        record=forward(model,tokens[lo:hi],lengths,[plan]*num_layers)
        comm=backward(model,record);first_fb_ms=maximum_ms(start)
        compile_stats=counters()
        logits,kl=ref(tokens,lengths);loss,ce=serial_loss(logits,kl,tokens,lengths);loss.backward()
        global_loss=record['loss'].detach().clone();dist.all_reduce(global_loss)
        compare(record['logits'],logits[lo:hi],f'b{batch}-logits',checks);compare(record['kl'],kl[lo:hi],f'b{batch}-kl',checks);compare(global_loss,loss,f'b{batch}-loss',checks)
        routes=[]
        for i,(core,rcore,stage,rin) in enumerate(zip(model.layers,ref.layers,record['stages'],ref.activation_inputs)):
            compare(stage['input'].grad,rin.grad[lo:hi],f'b{batch}-layer{i}-input-grad',checks)
            routes.append(dict(topk_mismatch=int((core.topk_ids.sort(1).values!=rcore.topk_ids[lo:hi].sort(1).values).any(1).sum()),moe_mismatch=int((core.route_ids!=rcore.route_ids[lo:hi]).any(1).sum())))
        refparams=dict(ref.named_parameters());nearzero=[]
        for name,p in model.named_parameters():
            q=refparams[name];compare(p.grad,q.grad,f'b{batch}-{name}-grad',checks)
            m=(p.grad.abs()<1e-7)&(q.grad.abs()<1e-7)
            if m.any():
                a=p.grad[m];bg=q.grad[m]
                nearzero.append(dict(parameter=name,elements=int(m.sum()),max_grad_difference=(a-bg).abs().max().item(),first_step_update_sensitivity=((a/(a.abs()+1e-8)-bg/(bg.abs()+1e-8)).abs().max().item()*1e-4)))
        opt.step();ropt.step()
        for name,p in model.named_parameters():compare(p,refparams[name],f'b{batch}-{name}-update',checks)
        details.append(dict(lengths=lengths,document_ids=b['document_ids'],token_sha256=b['sha256'],routes=routes,communication=comm,global_loss=global_loss.item(),
                            first_forward_backward_ms=first_fb_ms,compile_counters=compile_stats,budget=model.budget(n,world),peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                            embedding_gradient_norm=model.embedding.weight.grad.norm().item(),first_layer_parameter_gradient_norm=sum(p.grad.square().sum().item() for p in model.layers[0].parameters())**.5,
                            nearzero=sorted(nearzero,key=lambda x:x['first_step_update_sensitivity'],reverse=True)[:12]))
        del record,logits,kl,loss,ce;ref.activation_inputs=[]
    # Same saved numeric initial state and compiled kernels for every timed plan.
    for core in model.layers:core.audit_routes=False
    state=copy.deepcopy(model.state_dict());optstate=copy.deepcopy(opt.state_dict());timings={}
    for name,p in [('flat',LayerPlan('row','flat','flat',world)),('grouped',LayerPlan('row','grouped','grouped',world)),('auto',plan)]:
        model.load_state_dict(state);opt.load_state_dict(copy.deepcopy(optstate));windows=[]
        for step in range(4):
            opt.zero_grad(set_to_none=True);dist.barrier();torch.cuda.synchronize();start=time.perf_counter()
            rec=forward(model,tokens[lo:hi],lengths,p);backward(model,rec);opt.step();ms=maximum_ms(start)
            if step:windows.append(ms)
            del rec
        timings[name]=windows
    passed=all(v['passed'] for v in checks) and all(not(r['topk_mismatch'] or r['moe_mismatch']) for b in details for r in b['routes'])
    result=dict(status='PASS' if passed else 'FAIL',world=world,layers=num_layers,compiled=compiled,eps=1e-8,checks=checks,batches=details,timing_max_rank_ms=timings,
                plan=planning,snapshot=str(snapshot),host=socket.gethostname(),torch_version=torch.__version__,final_compile_counters=counters(),
                scope='Independent CSA ratio4 parameters, strict reverse layer VJP and single full-model SUM; reused core row-only plan, not full-LM/cross-layer optimization.')
    (out/f'rank{rank}.json').write_text(json.dumps(result,indent=2));statuses=[None]*world;dist.all_gather_object(statuses,result['status'])
    if rank==0:print(out,statuses,flush=True)
    dist.destroy_process_group()
    assert all(s=='PASS' for s in statuses),'Numerical failures retained in rank JSON'
if __name__=='__main__':run()
