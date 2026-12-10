"""Published tiny trace + artificial complete-byte fixture; no entropy workload claim."""
import ast,copy,json,os,time,subprocess,socket
from pathlib import Path
import numpy as np
import torch
import torch.distributed as dist
import cfp.runtime.blt_row as rt
from models.blt_reference import BLTCore,next_byte_loss
from workloads.blt.load import load_setting
from workloads.blt.published import load_published
ROOT=Path('/opt/cfp-workspace/src/cfp_next/experment')

def fixture(n,size):return [1]+[size]*(n//size)+([n%size] if n%size else [])
def metric(a,b):
    a=a.detach().float();b=b.detach().float();e=a-b
    return dict(abs=float(e.abs().max()) if e.numel() else 0.,rel=float(e.norm())/max(float(b.norm()),1e-12),reference_norm=float(b.norm()))
def counters():return {k:dict(torch._dynamo.utils.counters[k]) for k in ['stats','aot_autograd','graph_break']}
def max_ms(start):
    torch.cuda.synchronize();t=torch.tensor((time.perf_counter()-start)*1000,device='cuda');dist.all_reduce(t,op=dist.ReduceOp.MAX);return t.item()
def make():
    torch.manual_seed(991);m=BLTCore(encoder_window=2,decoder_window=2).cuda();o=torch.optim.AdamW(m.parameters(),lr=.001,eps=1e-5,weight_decay=.01);return m,o

def official_trace(b):
    ns={'torch':torch}
    for file,names in [('data/patcher.py',{'patch_start_ids_from_patch_start_mask','check_non_zero_after_zero','patch_lengths_from_start_ids','find_entropy_patch_start_ids'}),('model/blt.py',{'patch_ids_from_lengths','decoder_patch_ids_from_lengths'})]:
        path=ROOT/'materials/blt/bytelatent'/file
        nodes=[n for n in ast.parse(path.read_text()).body if isinstance(n,ast.FunctionDef) and n.name in names]
        exec(compile(ast.Module(body=nodes,type_ignores=[]),str(path),'exec'),ns)
    entropy=torch.tensor(b['entropy'][None],dtype=torch.float64)
    starts=ns['find_entropy_patch_start_ids'](entropy,threshold=b['threshold'],include_next_token=True)
    lens=ns['patch_lengths_from_start_ids'](starts,len(b['tokens'])+1)
    assert lens.tolist()==b['patches']
    assert ns['patch_ids_from_lengths'](lens,81)[0].tolist()==b['encoder_patch_ids'].tolist()
    assert ns['decoder_patch_ids_from_lengths'](lens,0,81)[0].tolist()==b['decoder_patch_ids'].tolist()
    return dict(status='PASS',tokens=81,bytes=79,patches=b['patches'],sum_lengths=int(lens.sum()),threshold=b['threshold'],token_sha256=b['token_sha256'],scope=b['scope'])

def run():
    torch.cuda.set_device(int(os.environ['LOCAL_RANK']));dist.init_process_group('nccl');torch.set_num_threads(1)
    rank=dist.get_rank();world=dist.get_world_size();job=os.environ['SLURM_JOB_ID'];snapshot=Path(os.environ['BLT_SNAPSHOT'])
    cache=Path('/opt/cfp-workspace/cache/cfp-next-inputs-20261210')/f'blt-global-{job}'/str(rank)
    os.environ['TORCHINDUCTOR_CACHE_DIR']=str(cache);os.environ['TRITON_CACHE_DIR']=str(cache/'triton')
    rt.block_queries=torch.compile(rt.block_queries,fullgraph=True,dynamic=True)
    out=ROOT/'runs'/f'blt-distributed-global-{job}';out.mkdir(exist_ok=True)
    trace=load_published(ROOT/'materials/blt');trace_check=official_trace(trace)
    real=load_setting(ROOT/'workloads/blt/settings.json','measurement_2048')
    data=[dict(kind='published-tiny-trace',tokens=torch.tensor(trace['tokens'],device='cuda'),lengths=[81],patches=trace['patches']),
          dict(kind='real-complete-byte-documents/artificial-patches',tokens=torch.tensor(real['tokens'].astype('int64'),device='cuda'),lengths=real['lengths'].tolist(),patches=[fixture(int(n),23) for n in real['lengths']],document_ids=real['document_ids'])]
    # Calibration is ONLY two real-byte prefixes with artificial boundaries,
    # disjoint split from the held-out real pack. Never profile on tiny trace.
    cb=load_setting(ROOT/'workloads/blt/settings.json','calibration_4096');cl=[96,80];cp=[fixture(n,13) for n in cl]
    ct=torch.tensor(np.concatenate([cb['tokens'][int(o):int(o)+n] for o,n in zip(cb['offsets'],cl)]).astype('int64'),device='cuda');ci=rt.row_ids(len(ct),'cuda')
    cm,co=make();profiles=[];cold=[]
    combinations=[('flat','row','flat'),('grouped','row','grouped'),('flat','replicated','grouped'),('grouped','replicated','flat')]
    for enc,glob,dec in combinations:
        torch.cuda.synchronize();start=time.perf_counter()
        rt.train_step(cm,co,ct[ci],cl,cp,(enc,dec),gradient_mode='bucket',global_strategy=glob);co.step()
        cold.append(dict(encoder=enc,global_strategy=glob,decoder=dec,warmup_ms=max_ms(start),counters=counters()))
        r=rt.train_step(cm,co,ct[ci],cl,cp,(enc,dec),profile=True,gradient_mode='bucket',global_strategy=glob);co.step()
        rows=[None]*world;dist.all_gather_object(rows,r['profile_ms'])
        profiles.append(dict(encoder=enc,global_strategy=glob,decoder=dec,max_rank_ms={k:max(v.get(k,0) for v in rows) for k in ['encoder_cross','global','global_materialize','decoder_cross']}))
    if rank==0:
        avg=lambda vals:sum(vals)/len(vals)
        gp=dict(encoder={e:avg([p['max_rank_ms']['encoder_cross'] for p in profiles if p['encoder']==e]) for e in ['flat','grouped']},
                global_materialize=avg([p['max_rank_ms']['global_materialize'] for p in profiles if p['global_strategy']=='replicated']),
                decoder={g:{d:next(p['max_rank_ms']['decoder_cross'] for p in profiles if p['global_strategy']==g and p['decoder']==d) for d in ['flat','grouped']} for g in ['row','replicated']})
        gp['global']={g:avg([p['max_rank_ms']['global'] for p in profiles if p['global_strategy']==g]) for g in ['row','replicated']}
        request=dict(world=world,width=16,window=2,calibration_fixtures=[dict(lengths=cl,patches=cp)],global_profiles=gp,calibration_scope='Real-byte prefixes/artificial patches only; disjoint from heldout measurement and published trace',profiles=profiles)
        (out/'request.json').write_text(json.dumps(request,indent=2));env=dict(os.environ);env['PYTHONPATH']=str(snapshot)+':'+str(ROOT)
        subprocess.run(['/opt/cfp-workspace/envs/cfp-reference/bin/python',str(snapshot/'cfp/blt_planner.py'),str(out/'request.json'),str(out/'plan.json')],env=env,check=True)
    dist.barrier();plan=json.load(open(out/'plan.json'))
    # Verify both real global interfaces plus selected mixed plan, deduplicated.
    chosen=(plan['organizations'][0],plan['global_strategy'],plan['organizations'][1])
    configs=list(dict.fromkeys([('flat','row','grouped'),('grouped','replicated','flat'),chosen]));reports=[]
    for enc,glob,dec in configs:
        m,opt=make();serial=copy.deepcopy(m);ropt=torch.optim.AdamW(serial.parameters(),lr=.001,eps=1e-5,weight_decay=.01)
        for batch,b in enumerate(data):
            tok=b['tokens'];lengths=b['lengths'];patches=b['patches'];ids=rt.row_ids(len(tok),'cuda');hs=[];es=[]
            def hook(target):
                def h(mod,args,out):out.retain_grad();target.append(out)
                return h
            h1=serial.encoder.register_forward_hook(hook(hs));h2=serial.embedding.register_forward_hook(hook(es))
            ropt.zero_grad(set_to_none=True);full=serial(tok,lengths,patches)['logits'];loss=next_byte_loss(full,tok,lengths);loss.backward();h1.remove();h2.remove()
            torch.cuda.reset_peak_memory_stats();torch.cuda.synchronize();start=time.perf_counter()
            r=rt.train_step(m,opt,tok[ids],lengths,patches,(enc,dec),gradient_mode='bucket',global_strategy=glob)
            fb=max_ms(start);err=dict(logits=metric(r['logits'],full[ids]),loss_abs=abs(float(r['loss'])-float(loss.detach())),encoder=metric(r['encoder_hidden_grad'],torch.cat([h.grad for h in hs])[ids]),embedding=metric(r['embedding_input_grad'],torch.cat([e.grad for e in es])[ids]),parameters={name:metric(p.grad,q.grad) for (name,p),q in zip(m.named_parameters(),serial.parameters())})
            err['all_gradients']=metric(torch.cat([p.grad.flatten() for p in m.parameters()]),torch.cat([p.grad.flatten() for p in serial.parameters()]))
            opt.step();ropt.step();err['updates']={name:metric(p,q) for (name,p),q in zip(m.named_parameters(),serial.parameters())}
            passed=err['logits']['abs']<3e-5 and err['loss_abs']<3e-6 and err['all_gradients']['rel']<3e-4 and all(v['abs']<3e-5 for v in list(err['parameters'].values())+list(err['updates'].values())) and err['encoder']['abs']<3e-5 and err['embedding']['abs']<3e-5
            reports.append(dict(config=[enc,glob,dec],batch=batch,input_kind=b['kind'],lengths=lengths,patch_counts=list(map(len,patches)),errors=err,passed=passed,counters=counters(),forward_backward_ms=fb,stats=r['stats'],peak_allocated_bytes=torch.cuda.max_memory_allocated()))
        del m,opt,serial,ropt
    # Held-out complete real pack with ARTIFICIAL boundaries; same compiled kernel
    # and numeric initial state for a tiny window, not representative timing.
    b=data[1];tok=b['tokens'];ids=rt.row_ids(len(tok),'cuda');timings={}
    for name,(enc,glob,dec) in [('flat-row',('flat','row','flat')),('grouped-replicated',('grouped','replicated','grouped')),('auto',chosen)]:
        m,opt=make();times=[]
        for i in range(4):
            dist.barrier();torch.cuda.synchronize();start=time.perf_counter()
            r=rt.train_step(m,opt,tok[ids],b['lengths'],b['patches'],(enc,dec),gradient_mode='bucket',global_strategy=glob);opt.step();ms=max_ms(start)
            if i:times.append(ms)
        timings[name]=times
    result=dict(status='PASS' if all(r['passed'] for r in reports) else 'FAIL',world=world,eps=1e-5,trace=trace_check,compile_warmups=cold,reports=reports,timing_max_rank_ms=timings,plan=plan,final_counters=counters(),snapshot=str(snapshot),host=socket.gethostname())
    (out/f'rank{rank}.json').write_text(json.dumps(result,indent=2));statuses=[None]*world;dist.all_gather_object(statuses,result['status'])
    if rank==0:print(out,statuses,flush=True)
    dist.destroy_process_group();assert all(v=='PASS' for v in statuses),statuses
if __name__=='__main__':run()
