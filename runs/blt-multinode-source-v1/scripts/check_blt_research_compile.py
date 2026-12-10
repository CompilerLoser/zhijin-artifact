"""Bounded research128 local block_queries compile; all communication/Cross eager."""
import copy,json,os,time,threading
from pathlib import Path
import torch
import torch.distributed as dist
import cfp.runtime.blt_row as rt
from models.blt_configuration import make_research,research128
from models.blt_reference import next_byte_loss
from workloads.blt.load import load_pack

def metric(a,b):
    a=a.detach().float();b=b.detach().float();return dict(abs=float((a-b).abs().max()),rel=float((a-b).norm()/b.norm().clamp_min(1e-12)))
def counters():return {k:dict(torch._dynamo.utils.counters[k]) for k in ('stats','frames','aot_autograd','graph_break','inductor')}
def cache_bytes(path):
    return sum(p.stat().st_size for p in path.rglob('*') if p.is_file())
def main():
    rank=int(os.environ['LOCAL_RANK']);cache=Path(os.environ['BLT_COMPILE_CACHE'])/str(rank)
    os.environ['TORCHINDUCTOR_CACHE_DIR']=str(cache/'inductor');os.environ['TRITON_CACHE_DIR']=str(cache/'triton')
    cache.mkdir(parents=True,exist_ok=True)
    torch.cuda.set_device(rank);dist.init_process_group('nccl');torch.set_num_threads(1)
    out=Path('runs')/f'blt-research-local-compile-{os.environ["SLURM_JOB_ID"]}';out.mkdir(exist_ok=True)
    # Private rank-only small cache monitor; launcher terminates siblings if this rank exits.
    stop=threading.Event()
    def guard():
        while not stop.wait(5):
            try:
                n=cache_bytes(cache)
                if n>240_000_000:
                    (out/f'cache-limit-rank{rank}.txt').write_text(str(n));os._exit(74)
            except FileNotFoundError:pass
    threading.Thread(target=guard,daemon=True).start()
    policy=rt.configure_local_math(compiled=True)
    data=[]
    for name in ('measurement_2048','measurement_4096'):
        b=load_pack('workloads/blt/manual_fixed4.json#'+name);b['tokens']=torch.tensor(b['tokens'],device='cuda',dtype=torch.long);b['ids']=rt.row_ids(len(b['tokens']),'cuda');data.append(b)
    observations=[];call_events=[];windows=[]
    def make():
        torch.manual_seed(991);m=make_research().cuda();return m,torch.optim.AdamW(m.parameters(),lr=.001,eps=1e-5,weight_decay=.01)
    shared=rt.block_queries;names={}
    def observed(block,*args):
        before=dict(torch._dynamo.utils.counters['stats']);t=time.perf_counter();result=shared(block,*args);after=dict(torch._dynamo.utils.counters['stats'])
        if before!=after:call_events.append(dict(block=names.get(id(block),'unknown'),before=before,after=after,call_wall_seconds=time.perf_counter()-t,values=list(args[0].shape),queries=len(args[1])))
        return result
    rt.block_queries=observed
    def register(m):
        names[id(m.encoder)]='encoder';names[id(m.decoder)]='decoder'
        names.update({id(b):'global_'+str(i) for i,b in enumerate(m.global_stack)})
    def save(status):
        (out/f'rank{rank}.json').write_text(json.dumps(dict(status=status,configuration=research128(),policy=policy,observations=observations,graph_events=call_events,windows=windows,counters=counters(),cache_bytes=cache_bytes(cache),cache=str(cache),scope='Manual fixed4 semantic fixtures, unknown entropy checkpoint; compiled local math only; no compiled calibration profile'),indent=2)+'\n')
    for strategy in ('row','replicated'):
        m,opt=make();register(m);serial=copy.deepcopy(m);ropt=torch.optim.AdamW(serial.parameters(),lr=.001,eps=1e-5,weight_decay=.01)
        for batch,b in enumerate(data):
            tok=b['tokens'];ids=b['ids'];ropt.zero_grad(set_to_none=True)
            expected=serial(tok,b['lengths'],b['patches'])['logits'];loss=next_byte_loss(expected,tok,b['lengths']);loss.backward()
            save('COMPILING_OR_CHECKING');dist.barrier();torch.cuda.synchronize();t=time.perf_counter()
            r=rt.train_step(m,opt,tok[ids],b['lengths'],b['patches'],('flat','flat'),global_strategy=strategy,gradient_mode='bucket');opt.step()
            torch.cuda.synchronize();elapsed=time.perf_counter()-t
            errors=dict(logits=metric(r['logits'],expected[ids]),loss_abs=abs(float(r['loss'])-float(loss)),gradients={name:metric(p.grad,q.grad) for (name,p),q in zip(m.named_parameters(),serial.parameters())})
            errors['all_gradients']=metric(torch.cat([p.grad.flatten() for p in m.parameters()]),torch.cat([p.grad.flatten() for p in serial.parameters()]))
            ropt.step();errors['updates']={name:metric(p,q) for (name,p),q in zip(m.named_parameters(),serial.parameters())}
            passed=errors['logits']['abs']<3e-5 and errors['loss_abs']<3e-6 and errors['all_gradients']['rel']<3e-4 and all(v['abs']<3e-5 for v in [*errors['gradients'].values(),*errors['updates'].values()])
            observations.append(dict(strategy=strategy,batch=batch,lengths=b['lengths'],patch_counts=list(map(len,b['patches'])),passed=passed,errors=errors,prepare_or_check_seconds=elapsed,counters=counters(),cache_bytes=cache_bytes(cache)));save('CHECKING')
            if rank==0:print(json.dumps(dict(strategy=strategy,batch=batch,passed=passed,seconds=elapsed,counters=counters())),flush=True)
            del expected,loss,r
        del m,opt,serial,ropt
    statuses=[None]*dist.get_world_size();dist.all_gather_object(statuses,all(r['passed'] for r in observations))
    if not all(statuses):save('NUMERICAL_FAIL');stop.set();dist.destroy_process_group();raise RuntimeError('Original numerical tolerances failed; no performance claim')
    # Fresh identical init/state for both layouts, same compiled callable. Returning
    # to oldshape is exercised by warmup and every subsequent1398->3671 cycle.
    states={g:make() for g in ('row','replicated')}
    for m,o in states.values():register(m)
    for cycle in range(4):
        order=('row','replicated') if cycle%2==0 else ('replicated','row')
        for strategy in order:
            m,o=states[strategy]
            for batch,b in enumerate(data):
                before=counters();dist.barrier();torch.cuda.synchronize();t=time.perf_counter()
                r=rt.train_step(m,o,b['tokens'][b['ids']],b['lengths'],b['patches'],('flat','flat'),global_strategy=strategy,gradient_mode='bucket');o.step()
                torch.cuda.synchronize();ms=(time.perf_counter()-t)*1000;maximum=torch.tensor(ms,device='cuda');dist.all_reduce(maximum,op=dist.ReduceOp.MAX)
                windows.append(dict(strategy=strategy,phase='warmup' if cycle==0 else 'window',cycle=cycle,batch=batch,local_ms=ms,max_rank_ms=maximum.item(),before=before,after=counters(),stats=r['stats']));del r
        save('MEASURING')
    save('PASS');stop.set();dist.destroy_process_group()
if __name__=='__main__':main()
