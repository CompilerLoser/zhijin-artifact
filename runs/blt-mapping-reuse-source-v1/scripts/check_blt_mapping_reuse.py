"""Same-step global-row request-map reuse; serialcheck then compiled-policy ablation."""
import copy,json,os,time,hashlib
from pathlib import Path
import torch
import torch.distributed as dist
import cfp.runtime.blt_row as rt
from models.blt_configuration import make_research
from models.blt_reference import next_byte_loss
from workloads.blt.load import load_pack

def metric(a,b):
    a=a.detach().float();b=b.detach().float();return dict(abs=float((a-b).abs().max()),rel=float((a-b).norm()/b.norm().clamp_min(1e-12)))
def counts():return dict(torch._dynamo.utils.counters['stats'])
def main():
    rank=int(os.environ['LOCAL_RANK']);cache=Path(os.environ['BLT_COMPILE_CACHE'])/str(rank)
    os.environ['TORCHINDUCTOR_CACHE_DIR']=str(cache/'inductor');os.environ['TRITON_CACHE_DIR']=str(cache/'triton')
    torch.cuda.set_device(rank);dist.init_process_group('nccl');torch.set_num_threads(1);rt.configure_local_math(True)
    out=Path('runs')/f'blt-mapping-reuse-{os.environ["SLURM_JOB_ID"]}';out.mkdir(exist_ok=True)
    def make():
        torch.manual_seed(991);m=make_research().cuda();return m,torch.optim.AdamW(m.parameters(),lr=.001,eps=1e-5,weight_decay=.01)
    data=[]
    for name in ('measurement_2048','measurement_4096'):
        b=load_pack('workloads/blt/manual_fixed4.json#'+name);b['tokens']=torch.tensor(b['tokens'],device='cuda',dtype=torch.long);b['ids']=rt.row_ids(len(b['tokens']),'cuda');data.append(b)
    events=[];metadata=[];stage=None;active_globals={}
    original_a2a=dist.all_to_all_single;original_fwd=rt.ordinary_forward;original_bwd=rt.ordinary_backward
    def observed_a2a(output,input,*args,**kwargs):
        if stage is not None:events.append(dict(stage=stage,dtype=str(input.dtype),input_shape=list(input.shape),output_shape=list(output.shape),input_splits=kwargs.get('input_split_sizes',args[1] if len(args)>1 else None),output_splits=kwargs.get('output_split_sizes',args[0] if len(args)>0 else None)))
        return original_a2a(output,input,*args,**kwargs)
    def observed_fwd(block,*args,**kwargs):
        nonlocal stage
        if id(block) in active_globals:stage='forward_'+str(active_globals[id(block)])
        r=original_fwd(block,*args,**kwargs)
        if stage is not None:metadata.append(dict(layer=active_globals[id(block)],metadata=id(r['metadata']),transfer=id(r['transfer']),leaf=id(r['values']),shape=list(r['values'].shape)))
        stage=None;return r
    def observed_bwd(record,block,dy):
        nonlocal stage
        if id(block) in active_globals:stage='backward_'+str(active_globals[id(block)])
        r=original_bwd(record,block,dy);stage=None;return r
    def instrumentation(m,on):
        nonlocal active_globals
        active_globals={id(b):i for i,b in enumerate(m.global_stack)}
        dist.all_to_all_single=observed_a2a if on else original_a2a
        rt.ordinary_forward=observed_fwd if on else original_fwd;rt.ordinary_backward=observed_bwd if on else original_bwd
    def step(m,o,b,reuse):
        r=rt.train_step(m,o,b['tokens'][b['ids']],b['lengths'],b['patches'],('flat','flat'),gradient_mode='bucket',global_strategy='row',reuse_global_mapping=reuse);o.step();return r
    reports=[];traces=[];windows=[]
    def save(status):
        import cfp.runtime.reuse as helper
        (out/f'rank{rank}.json').write_text(json.dumps(dict(status=status,reports=reports,traces=traces,windows=windows,compile_stats=counts(),graph_break=dict(torch._dynamo.utils.counters['graph_break']),helper_sha256=hashlib.sha256(Path(helper.__file__).read_bytes()).hexdigest(),recipe='blt-global-row-step-local-map-reuse-v1',local_kernel_policy='block_queries-fullgraph-dynamic-v1',cache=str(cache),scope='Manual4 semantic fixtures; unknownentropycheckpoint; no new planner calibration'),indent=2)+'\n')
    m,o=make();serial=copy.deepcopy(m);ro=torch.optim.AdamW(serial.parameters(),lr=.001,eps=1e-5,weight_decay=.01)
    for i,b in enumerate(data):
        ro.zero_grad(set_to_none=True);y=serial(b['tokens'],b['lengths'],b['patches'])['logits'];loss=next_byte_loss(y,b['tokens'],b['lengths']);loss.backward()
        events.clear();metadata.clear();instrumentation(m,True);before=counts();torch.cuda.synchronize();t=time.perf_counter();r=step(m,o,b,True);torch.cuda.synchronize();elapsed=time.perf_counter()-t;instrumentation(m,False)
        err=dict(logits=metric(r['logits'],y[b['ids']]),loss=abs(float(r['loss'])-float(loss)),gradients={n:metric(p.grad,q.grad) for (n,p),q in zip(m.named_parameters(),serial.parameters())})
        err['all_gradients']=metric(torch.cat([p.grad.flatten() for p in m.parameters()]),torch.cat([p.grad.flatten() for p in serial.parameters()]));ro.step();err['updates']={n:metric(p,q) for (n,p),q in zip(m.named_parameters(),serial.parameters())}
        ok=err['logits']['abs']<3e-5 and err['loss']<3e-6 and err['all_gradients']['rel']<3e-4 and all(v['abs']<3e-5 for v in [*err['gradients'].values(),*err['updates'].values()])
        assert r['stats']['global_metadata_objects']==r['stats']['global_transfer_maps']==1 and r['stats']['global_values_leaves']==6
        assert len(events)==14 and sum(e['dtype']=='torch.int64' for e in events)==2
        reports.append(dict(batch=i,lengths=b['lengths'],patch_counts=list(map(len,b['patches'])),passed=ok,errors=err,stats=r['stats'],before=before,after=counts(),prepare_check_seconds=elapsed))
        traces.append(dict(reuse=True,batch=i,events=copy.deepcopy(events),objects=copy.deepcopy(metadata)));save('CHECKING')
        del r,y,loss
    del m,o,serial,ro
    flags=[None]*dist.get_world_size();dist.all_gather_object(flags,all(r['passed'] for r in reports));assert all(flags),flags
    states={reuse:make() for reuse in (False,True)}
    for cycle in range(5):
        for reuse in ((False,True) if cycle%2==0 else (True,False)):
            m,o=states[reuse]
            for i,b in enumerate(data):
                # Only firstwarm collects actual call trace; measuredwindows no wrapper.
                observed=cycle==0;events.clear();metadata.clear();instrumentation(m,observed);before=counts()
                dist.barrier();torch.cuda.synchronize();t=time.perf_counter();r=step(m,o,b,reuse);torch.cuda.synchronize();ms=(time.perf_counter()-t)*1000;instrumentation(m,False)
                maximum=torch.tensor(ms,device='cuda');dist.all_reduce(maximum,op=dist.ReduceOp.MAX)
                if observed:
                    assert len(events)==(14 if reuse else 24)
                    assert sum(e['dtype']=='torch.int64' for e in events)==(2 if reuse else 12)
                    traces.append(dict(reuse=reuse,batch=i,events=copy.deepcopy(events),objects=copy.deepcopy(metadata)))
                windows.append(dict(reuse=reuse,phase='warmup' if cycle<2 else 'window',cycle=cycle,batch=i,max_rank_ms=maximum.item(),local_ms=ms,before=before,after=counts(),stats=r['stats']));del r
        save('MEASURING')
    save('PASS');dist.destroy_process_group()
if __name__=='__main__':main()
