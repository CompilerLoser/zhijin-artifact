"""Same N/P/text, fixed permuted patch lengths; no entropy or formal-benefit claim."""
import copy,json,os,time
from pathlib import Path
import torch
import torch.distributed as dist
import cfp.runtime.blt_row as rt
from models.blt_configuration import make_research
from models.blt_reference import next_byte_loss
from workloads.blt.load import load_pack

def metric(a,b):
    a=a.detach().float();b=b.detach().float();return dict(abs=float((a-b).abs().max()),rel=float((a-b).norm()/b.norm().clamp_min(1e-12)))
def counters():return dict(torch._dynamo.utils.counters['stats'])
def main():
    rank=int(os.environ['LOCAL_RANK']);cache=Path(os.environ['BLT_COMPILE_CACHE'])/str(rank)
    os.environ['TORCHINDUCTOR_CACHE_DIR']=str(cache/'inductor');os.environ['TRITON_CACHE_DIR']=str(cache/'triton')
    torch.cuda.set_device(rank);dist.init_process_group('nccl');torch.set_num_threads(1);rt.configure_local_math(True)
    source=Path(os.environ['BLT_SNAPSHOT']);cpu=json.loads((source/'cpu_access.json').read_text())
    out=Path('runs')/f'blt-controlled-layout-{os.environ["SLURM_JOB_ID"]}';out.mkdir(exist_ok=True)
    data=[]
    for layout in ('short_to_long','long_to_short'):
        b=load_pack('workloads/blt/controlled_patch_layout.json#'+layout);b['layout']=layout;b['tokens']=torch.tensor(b['tokens'],device='cuda',dtype=torch.long);b['ids']=rt.row_ids(len(b['tokens']),'cuda');data.append(b)
    assert torch.equal(data[0]['tokens'],data[1]['tokens']) and sorted(data[0]['patches'][0])==sorted(data[1]['patches'][0])
    def make():
        torch.manual_seed(991);m=make_research().cuda();return m,torch.optim.AdamW(m.parameters(),lr=.001,eps=1e-5,weight_decay=.01)
    original=rt.forward;actual=[]
    def observed(plan,*args,**kwargs):
        r=original(plan,*args,**kwargs)
        if plan.side=='encoder':
            actual.append(dict(stats=r['stats'],source_send_counts=r['transfer'].send_counts,source_recv_counts=r['transfer'].recv_counts,
                               exit_send_counts=r['conversion'].send_counts,exit_recv_counts=r['conversion'].recv_counts,
                               source_ID_elements=len(r['transfer'].request_order),exit_ID_elements=len(r['conversion'].request_order),
                               counts_elements_per_call=4,counts_calls=2,IDs_calls=2,values_calls=2,parameter_payload_width=128))
        return r
    reports=[];windows=[]
    def save(status):
        (out/f'rank{rank}.json').write_text(json.dumps(dict(status=status,reports=reports,windows=windows,compile_stats=counters(),graph_break=dict(torch._dynamo.utils.counters['graph_break']),scope='Controlled synthetic patch layout, same complete text,N3671/P919,not realentropy or formalbenefit;globalrep/decoderflat fixed',token_sha256=data[0]['document_token_sha256']),indent=2)+'\n')
    for enc in ('flat','grouped'):
        m,o=make();serial=copy.deepcopy(m);ro=torch.optim.AdamW(serial.parameters(),lr=.001,eps=1e-5,weight_decay=.01)
        for b in data:
            ro.zero_grad(set_to_none=True);y=serial(b['tokens'],b['lengths'],b['patches'])['logits'];loss=next_byte_loss(y,b['tokens'],b['lengths']);loss.backward()
            actual.clear();rt.forward=observed;torch.cuda.synchronize();t=time.perf_counter()
            r=rt.train_step(m,o,b['tokens'][b['ids']],b['lengths'],b['patches'],(enc,'flat'),global_strategy='replicated',gradient_mode='bucket');o.step();torch.cuda.synchronize();elapsed=time.perf_counter()-t;rt.forward=original
            err=dict(logits=metric(r['logits'],y[b['ids']]),loss=abs(float(r['loss'])-float(loss)),gradients={n:metric(p.grad,q.grad) for (n,p),q in zip(m.named_parameters(),serial.parameters())})
            err['all_gradients']=metric(torch.cat([p.grad.flatten() for p in m.parameters()]),torch.cat([p.grad.flatten() for p in serial.parameters()]));ro.step();err['updates']={n:metric(p,q) for (n,p),q in zip(m.named_parameters(),serial.parameters())}
            ok=err['logits']['abs']<3e-5 and err['loss']<3e-6 and err['all_gradients']['rel']<3e-4 and all(v['abs']<3e-5 for v in [*err['gradients'].values(),*err['updates'].values()])
            expected=cpu[b['layout']][enc];a=actual[0]
            assert a['stats']['query_population']==expected['population'][rank]
            assert a['stats']['requested_unique_rows']==expected['unique_source_rows'][rank]
            assert a['source_send_counts']==expected['source_send_counts'][rank] and a['exit_send_counts']==expected['exit_send_counts'][rank]
            assert a['source_recv_counts']==[v[rank] for v in expected['source_send_counts']] and a['exit_recv_counts']==[v[rank] for v in expected['exit_send_counts']]
            assert a['source_ID_elements']==sum(a['source_send_counts']) and a['exit_ID_elements']==sum(a['exit_send_counts'])
            assert r['stats']['encoder_cross']['counts_bytes']==expected['counts_bytes_per_rank']
            assert r['stats']['encoder_cross']['forward_payload_bytes']==(sum(a['source_send_counts'])+sum(a['exit_send_counts']))*128*4
            reports.append(dict(encoder=enc,layout=b['layout'],passed=ok,errors=err,actual_access=copy.deepcopy(a),cpu_access_matched=True,stats=r['stats'],prepare_check_seconds=elapsed,counters=counters(),last_patch_length=b['patches'][0][-1],empty_last_encoder_patch=b['patches'][0][-1]==1));save('CHECKING')
            del r,y,loss
        del m,o,serial,ro
    flags=[None]*dist.get_world_size();dist.all_gather_object(flags,all(r['passed'] for r in reports));assert all(flags),flags
    states={e:make() for e in ('flat','grouped')}
    for cycle in range(5):
        for enc in (('flat','grouped') if cycle%2==0 else ('grouped','flat')):
            m,o=states[enc]
            for b in data:
                before=counters();dist.barrier();torch.cuda.synchronize();t=time.perf_counter()
                r=rt.train_step(m,o,b['tokens'][b['ids']],b['lengths'],b['patches'],(enc,'flat'),global_strategy='replicated',gradient_mode='bucket');o.step();torch.cuda.synchronize();ms=(time.perf_counter()-t)*1000
                mx=torch.tensor(ms,device='cuda');dist.all_reduce(mx,op=dist.ReduceOp.MAX)
                windows.append(dict(encoder=enc,layout=b['layout'],phase='warmup' if cycle<2 else 'window',cycle=cycle,local_ms=ms,max_rank_ms=mx.item(),before=before,after=counters(),stats=r['stats']));del r
        save('MEASURING')
    save('PASS');dist.destroy_process_group()
if __name__=='__main__':main()
