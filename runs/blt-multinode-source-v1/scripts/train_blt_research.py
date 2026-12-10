"""BLT-only eager training windows, pinned 1785175 profile; no serial oracle."""
import argparse, hashlib, itertools, json, os, time
from pathlib import Path

def digest(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def key(plan): return (*plan['organizations'], plan['global_strategy'])

# Bump this identity when local kernels, layout conversions, VJP order or SUM
# policy change. Source hashes are provenance, not compatibility gates.
RECIPE = 'blt-global6-eager-row-halo-or-replica-cross-v1-bucket-sum'
DOMAIN = dict(max_tokens=176, max_doc_tokens=96, max_patches=46, max_docs=2)
RESEARCH_ENVELOPE = 256 * 1024**2  # conservative research estimate, not a proof

def binding_for(profile, config_hash, world):
    return dict(profile_sha256=digest(profile), configuration_sha256=config_hash,
                world=world, precision='float32', recipe=RECIPE+(':'+json.loads(Path(profile).read_text())['local_kernel_policy'] if json.loads(Path(profile).read_text()).get('local_kernel_policy','eager')!='eager' else '')+(':step-local-global-row-map-reuse-v1' if json.loads(Path(profile).read_text()).get('reuse_global_mapping',False) else ''), profile_job=json.loads(Path(profile).read_text()).get('profile_job',1785175))

def check_pack(b, domain=None):
    domain=DOMAIN if domain is None else domain
    import numpy as np
    lengths=b['lengths']; patches=b['patches']; tokens=np.asarray(b['tokens'])
    if not lengths or len(lengths)!=len(patches) or sum(lengths)!=len(tokens):
        raise ValueError('invalid document lengths/patch list')
    offset=0
    for doc_index,(n,p) in enumerate(zip(lengths,patches)):
        t=tokens[offset:offset+n]; q=np.asarray(p)
        if n<2 or t.dtype.kind not in 'iu' or t[0]!=1 or t[-1]!=2 or not np.all((t[1:-1]>=4)&(t[1:-1]<=259)):
            raise ValueError('expected complete BOS/byte+4/EOS document')
        if q.ndim!=1 or q.dtype.kind not in 'iu' or not len(q) or q[0]!=1 or np.any(q<=0) or q.sum()!=n+1:
            raise ValueError('positive integer patches, first=1 and sum=N+1 required')
        enc=np.searchsorted(q.cumsum(),np.arange(n),side='right')
        dec=np.searchsorted(q[1:].cumsum(),np.arange(n),side='right')
        if np.any(dec>=len(q)) or np.any(q.cumsum()[dec]-1>np.arange(n)):
            raise ValueError('invalid decoder causal displacement')
        if 'documents' in b:
            d=b['documents'][doc_index]
            if d['encoder_patch_ids']!=enc.tolist() or d['decoder_patch_ids']!=dec.tolist():
                raise ValueError('metadata disagrees with encoder/decoder mapping')
        offset+=n
    shape=dict(tokens=len(tokens),doc_tokens=max(lengths),patches=sum(map(len,patches)),docs=len(lengths))
    if any(shape[k]>domain['max_'+k] for k in shape):
        raise ValueError('Outside research shape domain: revise budget/profile for '+str(shape))
    return shape

def prepare(args):
    from cfp.blt_planner import solve_global
    from models.blt_configuration import research128, identity
    request=json.loads(Path(args.profile).read_text())
    assert request['configuration']==research128() and request['configuration_sha256']==identity(research128())
    assert request['world'] in (4,8)
    domain=request.get('shape_domain',DOMAIN)
    envelope=request['global_memory_envelope_bytes'] if 'training_budget' in request else {g:RESEARCH_ENVELOPE for g in ('row','replicated')}
    binding=binding_for(args.profile,identity(research128()),request['world'])
    provenance=dict(runtime_sha256=digest(Path(os.environ['BLT_SNAPSHOT'])/'cfp/runtime/blt_row.py'))
    results={}
    for mode in ('full','flat-only'):
        req=dict(request,candidate_mode=mode,global_memory_envelope_bytes=envelope); plan=solve_global(req)
        cross=['flat'] if mode=='flat-only' else ['flat','grouped']; prof=req['global_profiles']; candidates=[]
        for e,g,d in itertools.product(cross,['row','replicated'],cross):
            if req['global_memory_envelope_bytes'][g]>req['memory_budget_bytes']:continue
            cost=prof['encoder'][e]+prof['global'][g]+prof['decoder'][g][d]+(prof['global_materialize'] if g=='replicated' else 0.)
            candidates.append(dict(choice=[e,d,g],objective=cost))
        best=min(c['objective'] for c in candidates)
        assert abs(plan['objective_value']-best)<1e-7
        assert any(tuple(c['choice'])==key(plan) and abs(c['objective']-best)<1e-7 for c in candidates)
        plan.update(local_kernel_policy=request.get('local_kernel_policy','eager'),binding=binding,source_provenance=provenance,shape_domain=domain,original_profile_memory_envelope_bytes=request['global_memory_envelope_bytes'],memory_scope=request.get('training_budget',{}).get('scope','256 MiB conservative research estimate per rank; not a liveness guarantee'),enumeration=candidates,enumeration_check='PASS')
        results[mode]=plan
    out=Path(args.plans);out.mkdir(parents=True,exist_ok=True)
    for mode,plan in results.items():(out/f'{mode}.json').write_text(json.dumps(plan,indent=2)+'\n')
    print(json.dumps({m:dict(choice=key(p),objective=p['objective_value'],enumeration='PASS') for m,p in results.items()}))

def candidate_predictions(request):
    p=request['global_profiles'];rows=[]
    for e,g,d in itertools.product(('flat','grouped'),('row','replicated'),('flat','grouped')):
        factors=dict(encoder_x=p['encoder'][e],global_x=p['global'][g],global_decoder_z=p['decoder'][g][d],replica_y=p['global_materialize'] if g=='replicated' else 0.)
        rows.append(dict(id='-'.join((e,g,d)),encoder=e,global_strategy=g,decoder=d,
                         predicted_ms=sum(factors.values()),factors=factors,
                         shared_global_replica_materializations=int(g=='replicated'),
                         global_layer_source_fetches=6 if g=='row' else 0,
                         decoder_source_fetches=int(g=='row'),
                         decoder_reuses_global_replica=g=='replicated',
                         cross_output_to_row_conversions=2,decoder_query_regroup_conversions=1,
                         memory_estimate_bytes=request['global_memory_envelope_bytes'][g]))
    return rows

def candidate_windows(args,request,data,plans,binding,out):
    import torch
    import torch.distributed as dist
    import cfp.runtime.blt_row as rt
    from models.blt_configuration import make_research
    candidates=candidate_predictions(request)
    if args.candidate_ids:
        requested=list(dict.fromkeys(args.candidate_ids))
        assert len(requested)<=3 and set(requested)<=set(c['id'] for c in candidates)
        candidates=[next(c for c in candidates if c['id']==name) for name in requested]
    states=[];rank=dist.get_rank()
    if args.windows>3 or args.warmup not in (1,2):raise ValueError('bounded candidate sweep: warmup1/2, windows<=3')
    for c in candidates:
        torch.manual_seed(args.seed);m=make_research().cuda();o=torch.optim.AdamW(m.parameters(),lr=.001,eps=1e-5,weight_decay=.01)
        aliases=[name for name,p in plans.items() if p['organizations']==[c['encoder'],c['decoder']] and p['global_strategy']==c['global_strategy']]
        states.append(dict(model=m,optimizer=o,candidate=c,aliases=aliases,steps=[]))
    orders=[];torch.cuda.reset_peak_memory_stats()
    for cycle in range(args.warmup+args.windows):
        phase='warmup' if cycle<args.warmup else 'window';w=cycle-args.warmup
        order=list(range(len(candidates)))
        if phase=='window':
            if w%2:order.reverse()
            shift=0 if len(candidates)==2 else (w*3)%len(candidates);order=order[shift:]+order[:shift]
        orders.append(dict(phase=phase,cycle=cycle,ids=[candidates[i]['id'] for i in order]))
        for i in order:
            state=states[i];c=state['candidate'];m=state['model'];o=state['optimizer']
            for pack,b in enumerate(data):
                dist.barrier();torch.cuda.synchronize();start=time.perf_counter()
                r=rt.train_step(m,o,b['local_tokens'],b['lengths'],b['patches'],(c['encoder'],c['decoder']),profile=False,gradient_mode='bucket',global_strategy=c['global_strategy'],reuse_global_mapping=request.get('reuse_global_mapping',False));o.step()
                torch.cuda.synchronize();elapsed=(time.perf_counter()-start)*1000
                maximum=torch.tensor(elapsed,device='cuda');dist.all_reduce(maximum,op=dist.ReduceOp.MAX)
                state['steps'].append(dict(phase=phase,cycle=cycle,pack=pack,local_ms=elapsed,max_rank_ms=maximum.item(),loss=float(r['loss']),stats=r['stats'],compile_stats=dict(torch._dynamo.utils.counters['stats'])))
                del r
    reports=[]
    for state in states:
        m=state['model'];o=state['optimizer'];updates=sorted({int(v['step'].item()) for v in o.state.values()})
        assert updates==[(args.warmup+args.windows)*len(data)] and all(torch.isfinite(p).all() for p in m.parameters())
        reports.append(dict(candidate=state['candidate'],aliases=state['aliases'],optimizer_steps=updates,steps=state['steps']))
    result=dict(status='PASS',rank=rank,world=dist.get_world_size(),device=torch.cuda.get_device_name(),binding=binding,
                source_provenance=dict(entry_sha256=digest(__file__),runtime_sha256=digest(rt.__file__)),
                reports=reports,orders=orders,seed=args.seed,warmup_cycles=args.warmup,windows=args.windows,
                all_candidates_resident_peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                packs=[dict(path=b['path'],lengths=b['lengths'],patch_counts=list(map(len,b['patches'])),document_token_sha256=b['document_token_sha256'],scope=b['scope']) for b in data],
                scope='Manual fixed4 semantic fixtures; unknown entropy checkpoint. Independent resident model/AdamW states, same seed and continuous update sequence. Metadata/comm/FB/SUM/AdamW timed; no oracle or phase profiler; no measurement feedback to calibration. Peak covers all resident states, not one candidate.')
    (out/f'rank{rank}.json').write_text(json.dumps(result,indent=2)+'\n')
    if rank==0:print(json.dumps(dict(status='PASS',output=str(out),candidates=len(candidates),steps_per_candidate=(args.warmup+args.windows)*len(data))),flush=True)

def run(args):
    import torch
    import torch.distributed as dist
    import cfp.runtime.blt_row as rt
    from models.blt_configuration import research128, identity, make_research
    from workloads.blt.load import load_pack
    torch.cuda.set_device(int(os.environ['LOCAL_RANK']));dist.init_process_group('nccl');torch.set_num_threads(1)
    rank=dist.get_rank();world=dist.get_world_size();snapshot=Path(os.environ['BLT_SNAPSHOT'])
    import cfp.runtime.transport as tr
    import cfp.runtime.executor as ex
    assert Path(tr.__file__).is_relative_to(snapshot) and Path(ex.__file__).is_relative_to(snapshot)
    request=json.loads(Path(args.profile).read_text());config=research128()
    kernel_policy=request.get('local_kernel_policy','eager')
    if kernel_policy!='eager':
        if kernel_policy!='block_queries-fullgraph-dynamic-v1':raise ValueError('unsupported local kernel policy')
        cache=Path(os.environ['BLT_COMPILE_CACHE'])/str(rank)
        os.environ['TORCHINDUCTOR_CACHE_DIR']=str(cache/'inductor');os.environ['TRITON_CACHE_DIR']=str(cache/'triton')
        rt.configure_local_math(compiled=True)
    binding=binding_for(args.profile,identity(config),world)
    assert request['configuration']==config and world==request['world'] and world in (4,8)
    data=[]
    for path in args.packs:
        b=load_pack(path)
        b['shape']=check_pack(b,request.get('shape_domain',DOMAIN))
        b['path']=path;b['local_tokens']=torch.tensor(b['tokens'],device='cuda')[rt.row_ids(len(b['tokens']),'cuda')];data.append(b)
    plans={m:json.loads((Path(args.plans)/f'{m}.json').read_text()) for m in args.modes}
    if args.plan!='auto': plans={'fixed':json.loads(Path(args.plan).read_text())}
    for p in plans.values():
        assert p['binding']==binding and p['configuration_sha256']==identity(config)
        assert p['shape_domain']==request.get('shape_domain',DOMAIN)
        expected_envelope=request['global_memory_envelope_bytes'] if 'training_budget' in request else {g:RESEARCH_ENVELOPE for g in ('row','replicated')}
        assert p['global_memory_envelope_bytes']==expected_envelope
        assert max(expected_envelope.values())<=p['memory_budget_bytes']
        assert p['organizations'][0] in ('flat','grouped') and p['organizations'][1] in ('flat','grouped') and p['global_strategy'] in ('row','replicated')
    if args.all_candidates or args.candidate_ids:
        out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
        candidate_windows(args,request,data,plans,binding,out)
        dist.destroy_process_group();return
    groups={}
    for mode,p in plans.items():groups.setdefault(key(p),[]).append(mode)
    out=Path(args.output);out.mkdir(parents=True,exist_ok=True);reports=[]
    if rank==0:print(json.dumps(dict(scope='Research shape domain; per-input provenance below; numerical evidence only historical fixtures; noisy old profile, not Evaluation',packs=[dict(path=b['path'],lengths=b['lengths'],patch_counts=list(map(len,b['patches'])),scope=b['scope'],model_revisions=[d['model_revision'] for d in b['documents']]) for b in data])),flush=True)
    for (enc,dec,glob),modes in groups.items():
        torch.manual_seed(args.seed);model=make_research().cuda();opt=torch.optim.AdamW(model.parameters(),lr=.001,eps=1e-5,weight_decay=.01)
        initial=float(next(model.parameters()).detach().double().sum());steps=[]
        for phase,cycles in [('warmup',args.warmup),('window',args.windows)]:
            torch.cuda.reset_peak_memory_stats()
            for cycle in range(cycles):
                for index,b in enumerate(data):
                    dist.barrier();torch.cuda.synchronize();start=time.perf_counter()
                    result=rt.train_step(model,opt,b['local_tokens'],b['lengths'],b['patches'],(enc,dec),profile=False,gradient_mode='bucket',global_strategy=glob,reuse_global_mapping=request.get('reuse_global_mapping',False))
                    opt.step();torch.cuda.synchronize();elapsed=(time.perf_counter()-start)*1000
                    maximum=torch.tensor(elapsed,device='cuda');dist.all_reduce(maximum,op=dist.ReduceOp.MAX)
                    steps.append(dict(phase=phase,cycle=cycle,pack=index,local_ms=elapsed,max_rank_ms=maximum.item(),loss=float(result['loss']),stats=result['stats']))
                    del result
            peaks=torch.tensor([torch.cuda.max_memory_allocated(),torch.cuda.max_memory_reserved()],device='cuda',dtype=torch.int64);dist.all_reduce(peaks,op=dist.ReduceOp.MAX)
            if phase=='warmup':warm_peak=peaks.tolist()
        assert all(torch.isfinite(p).all() for p in model.parameters())
        optimizer_steps=sorted(set(int(s['step'].item()) for s in opt.state.values()))
        assert optimizer_steps==[(args.warmup+args.windows)*len(data)]
        reports.append(dict(modes=modes,organizations=[enc,dec],global_strategy=glob,seed=args.seed,optimizer_steps=optimizer_steps,
                            initial_first_parameter_sum=initial,final_first_parameter_sum=float(next(model.parameters()).detach().double().sum()),
                            warmup_peak_allocated_reserved=warm_peak,window_peak_allocated_reserved=peaks.tolist(),steps=steps))
        del model,opt
    output=dict(status='PASS',rank=rank,world=world,device=torch.cuda.get_device_name(),torch_version=torch.__version__,binding=binding,source_provenance=dict(runtime_sha256=digest(rt.__file__),entry_sha256=digest(__file__)),shape_domain=request.get('shape_domain',DOMAIN),
                mathematical_evidence_job=request.get('mathematical_evidence_job',1785175),oracle_created=False,profile=False,scope='Eager fixture entry check; no speedup claim; metadata/communication/backward/parameter bucket/AdamW included; CPU file import excluded',
                reports=reports,packs=[dict(path=b['path'],lengths=b['lengths'],patch_counts=list(map(len,b['patches'])),document_token_sha256=b['document_token_sha256'],scope=b['scope']) for b in data])
    (out/f'rank{rank}.json').write_text(json.dumps(output,indent=2)+'\n')
    if rank==0:print(json.dumps(dict(status='PASS',output=str(out),measured_plans=len(groups))),flush=True)
    dist.destroy_process_group()

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--prepare',action='store_true');p.add_argument('--all-candidates',action='store_true');p.add_argument('--candidate-ids',nargs='+');p.add_argument('--list-candidates',action='store_true')
    p.add_argument('--profile',default='runs/blt-research-1785175/request.json');p.add_argument('--plans',default='runs/blt-training-plans-v2')
    p.add_argument('--plan',default='auto',help='auto uses prepared solver plans; otherwise a bound plan JSON')
    p.add_argument('--modes',nargs='+',default=['full','flat-only'],choices=['full','flat-only'])
    p.add_argument('--packs',nargs='+',default=['workloads/blt/entropy_example/input_1doc.json','workloads/blt/entropy_example/input_2doc.json'])
    p.add_argument('--materials',default='materials/blt');p.add_argument('--output',default='runs/blt-training-entry')
    p.add_argument('--warmup',type=int,default=1);p.add_argument('--windows',type=int,default=3);p.add_argument('--seed',type=int,default=991)
    a=p.parse_args()
    if a.warmup<1 or a.windows<1:p.error('positive warmup/windows required')
    if a.list_candidates:print(json.dumps(candidate_predictions(json.loads(Path(a.profile).read_text())),indent=2))
    else:prepare(a) if a.prepare else run(a)
