"""Small complete documents, serial LM oracle vs row LM; FP32 AdamW eps=1e-8."""
import os,json,hashlib,ast,types,time
from pathlib import Path
import numpy as np
import torch
import torch.distributed as dist
from torch.nn import functional as F
from scripts.bench_dsk_local import setup,compare,counters,ROOT
from models.dsk_lm import DSKLM,serial_loss
from models.dsk_row import LayerPlan
from cfp.runtime.dsk_lm import forward,backward
from workloads.dsk.load import load_setting

def batches():
    pack=load_setting(ROOT/'workloads/dsk/settings.json','calibration_controlled_short8192')
    result=[]
    for ids in ([0,3],[2,4]):
        docs=[pack['tokens'][pack['offsets'][i]:pack['offsets'][i+1]] for i in ids]
        result.append(dict(tokens=np.concatenate(docs),lengths=[len(v) for v in docs],document_ids=[pack['document_ids'][i] for i in ids],
            sha256=hashlib.sha256(np.concatenate(docs).astype('<i4').tobytes()).hexdigest()))
    return result

def official_head_check(model,checks):
    # Execute exact fixed official pure hc_head method only, not inference cache.
    source=ROOT/'materials/dsk/inference/model.py'
    tree=ast.parse(source.read_text());cls=next(x for x in tree.body if isinstance(x,ast.ClassDef) and x.name=='ParallelHead')
    method=next(x for x in cls.body if isinstance(x,ast.FunctionDef) and x.name=='hc_head')
    mod=ast.Module(body=[method],type_ignores=[]);scope=dict(torch=torch,F=F)
    exec(compile(ast.fix_missing_locations(mod),str(source),'exec'),scope)
    torch.manual_seed(19);x=torch.randn(7,model.c['hc_mult'],model.c['width'],device='cuda')*.1;x.requires_grad_()
    own=model.logits(x)
    obj=types.SimpleNamespace(norm_eps=model.c['norm_eps'],hc_eps=model.c['hc_eps'])
    z=scope['hc_head'](obj,x[None],model.hc_head_fn,model.hc_head_scale,model.hc_head_base)[0]
    z=z*torch.rsqrt(z.square().mean(-1,keepdim=True)+model.c['norm_eps'])*model.norm
    official=F.linear(z,model.head.weight)
    compare(own,official,'single-device-official-head',checks)
    a=torch.autograd.grad(own.square().mean(),x)[0];b=torch.autograd.grad(official.square().mean(),x)[0]
    compare(a,b,'single-device-official-head-input-grad',checks)

def run():
    rank,world,c,out=setup('dsk-lm');packs=batches();records=[]
    compiled=os.environ.get('DSK_COMPILE','0')=='1'
    for org in ['flat','grouped']:
        model=DSKLM(c,packs[0]['lengths'],True);ref=DSKLM(c,packs[0]['lengths'])
        model.core.configure_local(compiled,'none');model.core.audit_routes=True;ref.core.audit_routes=True
        opt=torch.optim.AdamW(model.parameters(),lr=1e-4,eps=1e-8);ropt=torch.optim.AdamW(ref.parameters(),lr=1e-4,eps=1e-8)
        checks=[];official_head_check(model,checks);details=[]
        for batch,b in enumerate(packs):
            lengths=b['lengths'];n=sum(lengths);block=(n+world-1)//world;lo=rank*block;hi=min(n,lo+block)
            tokens=torch.tensor(b['tokens'].astype(np.int64),device='cuda')
            opt.zero_grad(set_to_none=True);ropt.zero_grad(set_to_none=True);torch.cuda.reset_peak_memory_stats()
            plan=LayerPlan('row',org,org,world)
            record=forward(model,tokens[lo:hi],lengths,plan)
            logits,kl=ref(tokens,lengths);loss,ce=serial_loss(logits,kl,tokens,lengths)
            global_loss=record['loss'].detach().clone();dist.all_reduce(global_loss)
            global_ce=record['ce'].detach().clone();dist.all_reduce(global_ce)
            compare(record['logits'],logits[lo:hi],f'b{batch}-logits',checks);compare(global_loss,loss,f'b{batch}-loss',checks);compare(global_ce,ce,f'b{batch}-next-token-ce',checks)
            routes=dict(topk_mismatch=int((model.core.topk_ids.sort(1).values!=ref.core.topk_ids[lo:hi].sort(1).values).any(1).sum()),moe_mismatch=int((model.core.route_ids!=ref.core.route_ids[lo:hi]).any(1).sum()))
            comm=backward(model,record);loss.backward()
            refparams=dict(ref.named_parameters());nearzero=[]
            for name,p in model.named_parameters():
                q=refparams[name];compare(p.grad,q.grad,f'b{batch}-{name}-grad',checks)
                # AdamW eps=1e-8-sensitive elements explicitly separated from
                # parameter-relative update comparisons; no epsilon adjustment.
                m=(p.grad.abs()<1e-7)&(q.grad.abs()<1e-7)
                if m.any():
                    a=p.grad[m];bgrad=q.grad[m]
                    impact=((a/(a.abs()+1e-8))-(bgrad/(bgrad.abs()+1e-8))).abs().max().item()*1e-4
                    nearzero.append(dict(parameter=name,elements=int(m.sum()),max_grad_difference=(a-bgrad).abs().max().item(),first_step_update_sensitivity=impact))
            opt.step();ropt.step()
            for name,p in model.named_parameters():compare(p,refparams[name],f'b{batch}-{name}-update',checks)
            details.append(dict(lengths=lengths,document_ids=b['document_ids'],token_sha256=b['sha256'],routes=routes,communication=comm,
                global_loss=global_loss.item(),global_ce=global_ce.item(),budget=model.budget(n,world),peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                nearzero_gradient_groups=sorted(nearzero,key=lambda x:x['first_step_update_sensitivity'],reverse=True)[:8],compile_counters=counters()))
            del record,logits,kl,loss,ce
        records.append(dict(organization=org,checks=checks,batches=details))
        del model,ref,opt,ropt
    passed=all(x['passed'] for r in records for x in r['checks']) and all(not(b['routes']['topk_mismatch'] or b['routes']['moe_mismatch']) for r in records for b in r['batches'])
    result=dict(status='PASS' if passed else 'FAIL',world=world,compiled=compiled,eps=1e-8,records=records,
        snapshot=os.environ['DSK_SNAPSHOT'],scope='Random reduced one-layer CSA ratio4 LM, real DSK IDs, official HC head equations. No pretrained weights, MTP, ratio128, or published model claim.')
    (out/f'rank{rank}.json').write_text(json.dumps(result,indent=2));statuses=[None]*world;dist.all_gather_object(statuses,result['status'])
    if rank==0:print(out,statuses,flush=True)
    dist.destroy_process_group()
if __name__=='__main__':run()
