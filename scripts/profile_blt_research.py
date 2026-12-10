"""BLT local-factor calibration over an explicitly declared complete-batch list."""
import argparse,json,os,time,statistics,subprocess,threading
from pathlib import Path
import torch
import torch.distributed as dist
import cfp.runtime.blt_row as rt
from workloads.blt.load import load_pack
from models.blt_configuration import make_research
from train_blt_research import check_pack,digest
CONTEXTS=[('flat','row','flat'),('grouped','row','grouped'),('flat','replicated','grouped'),('grouped','replicated','flat')]

def main(args):
    torch.cuda.set_device(int(os.environ['LOCAL_RANK']));dist.init_process_group('nccl');torch.set_num_threads(1)
    rank=dist.get_rank();world=dist.get_world_size();assert world in (4,8)
    job=os.environ['SLURM_JOB_ID'];out=Path('runs')/f'blt-batch-profile-{job}';out.mkdir(exist_ok=True)
    if args.compile_local:
        cache=Path(os.environ['BLT_COMPILE_CACHE'])/str(rank)
        os.environ['TORCHINDUCTOR_CACHE_DIR']=str(cache/'inductor');os.environ['TRITON_CACHE_DIR']=str(cache/'triton')
        rt.configure_local_math(compiled=True)
        def guard():
            while True:
                time.sleep(5)
                try:
                    if sum(p.stat().st_size for p in cache.rglob('*') if p.is_file())>240_000_000:os._exit(74)
                except FileNotFoundError:pass
        threading.Thread(target=guard,daemon=True).start()
    snapshot=Path(os.environ['BLT_SNAPSHOT']);original=Path('runs/blt-complete-manual-1785308/request.json');request=json.loads(original.read_text());request['world']=world;request['reuse_global_mapping']=args.reuse_global_mapping
    request['local_kernel_policy']='block_queries-fullgraph-dynamic-v1' if args.compile_local else 'eager'
    def batch(path):
        b=load_pack(path);check_pack(b,request['shape_domain']);assert b['split']=='calibration'
        b['path']=path;b['local']=torch.tensor(b['tokens'],device='cuda',dtype=torch.long)[rt.row_ids(len(b['tokens']),'cuda')]
        return b
    batches=[batch(path) for path in args.calibration_batches]
    if any(len(b['lengths'])!=1 for b in batches):raise ValueError('This profile setting requires one complete document per training step')
    def describe(b):
        pc=list(map(len,b['patches']))
        return dict(path=b['path'],lengths=b['lengths'],patch_counts=pc,total_patches=sum(pc),sum_patch_doc_squared=sum(p*p for p in pc),
                    row_global_calls=6,replicated_global_calls=6*len(pc),document_ids=b['document_ids'],token_sha256=b['document_token_sha256'],text_sha256=[d['text_sha256'] for d in b['documents']],scope=b['scope'])
    def make():
        torch.manual_seed(991);m=make_research().cuda();return m,torch.optim.AdamW(m.parameters(),lr=.001,eps=1e-5,weight_decay=.01)
    local_raw=[];gathered_raw=[]
    def step(m,o,b,choice,phase,cycle,context,batch_index,profile,section):
        e,g,d=choice;dist.barrier();torch.cuda.synchronize();t=time.perf_counter()
        r=rt.train_step(m,o,b['local'],b['lengths'],b['patches'],(e,d),profile=profile,gradient_mode='bucket',global_strategy=g,reuse_global_mapping=args.reuse_global_mapping);o.step()
        torch.cuda.synchronize();elapsed=(time.perf_counter()-t)*1000
        v=dict(section=section,phase=phase,cycle=cycle,context=context,batch=batch_index,choice=list(choice),full_step_ms=elapsed,profile_enabled=profile,phases=r['profile_ms'],stats=r['stats'],loss=float(r['loss']),compile_stats=dict(torch._dynamo.utils.counters['stats']))
        local_raw.append(v);allr=[None]*world;dist.all_gather_object(allr,v)
        if rank==0:gathered_raw.append(dict(**{k:v[k] for k in ('section','phase','cycle','context','batch','choice','profile_enabled')},max_rank_full_step_ms=max(x['full_step_ms'] for x in allr),max_rank_phases={k:max(x['phases'].get(k,0.) for x in allr) for k in ('encoder_cross','global','global_materialize','decoder_cross')},rank_samples=allr))
    # Small diagnostic, independent initial state per packing/global policy.
    packed=batch('workloads/blt/manual_fixed4.json#calibration_4096')
    singles=[next(b for b in batches if b['document_ids']==[did]) for did in packed['document_ids']]
    diagnostic_batches={'packed':[packed],'single':singles};diag_states={}
    for packing in ('packed','single'):
        for g in ('row','replicated'):diag_states[(packing,g)]=make()
    for cycle in range(3):
        phase=('warmup','unprofiled','profile')[cycle]
        order=list(diag_states);order=order[cycle:]+order[:cycle]
        for packing,g in order:
            m,o=diag_states[(packing,g)]
            for j,b in enumerate(diagnostic_batches[packing]):step(m,o,b,('flat',g,'flat'),phase,cycle,packing,j,phase=='profile','packing_diagnostic')
    del diag_states,m,o
    states=[make() for _ in CONTEXTS];orders=[]
    # One full warm cycle visits every declared shape, then3complete samplecycles.
    for cycle in range(4):
        order=list(range(4));shift=cycle%4;order=order[shift:]+order[:shift]
        if cycle%2:order.reverse()
        orders.append(order)
        for context in order:
            m,o=states[context]
            for j,b in enumerate(batches):step(m,o,b,CONTEXTS[context],'warmup' if cycle==0 else 'profile',cycle,context,j,cycle>0,'calibration')
    for m,o in states:assert {int(s['step'].item()) for s in o.state.values()}=={4*len(batches)}
    (out/f'calibration-rank{rank}.json').write_text(json.dumps(dict(samples=local_raw,orders=orders,source_sha256=digest(__file__)),indent=2)+'\n')
    if rank==0:
        measured=[s for s in gathered_raw if s['section']=='calibration' and s['phase']=='profile']
        # Each shape gets equal weight irrespective of token count or step duration.
        def factor(key,predicate):
            perbatch=[statistics.median(s['max_rank_phases'][key] for s in measured if s['batch']==j and predicate(s['choice'])) for j in range(len(batches))]
            return sum(perbatch)/len(perbatch)
        gp=dict(encoder={e:factor('encoder_cross',lambda c:c[0]==e) for e in ('flat','grouped')},global_materialize=factor('global_materialize',lambda c:c[1]=='replicated'),decoder={g:{d:factor('decoder_cross',lambda c:c[1]==g and c[2]==d) for d in ('flat','grouped')} for g in ('row','replicated')})
        gp['global']={g:factor('global',lambda c:c[1]==g) for g in ('row','replicated')}
        contexts=[dict(choice=list(c),batch=j,phase_medians={k:statistics.median(s['max_rank_phases'][k] for s in measured if s['context']==i and s['batch']==j) for k in ('encoder_cross','global','global_materialize','decoder_cross')}) for i,c in enumerate(CONTEXTS) for j in range(len(batches))]
        request.update(global_profiles=gp,profile_job=int(job),parent_profile_sha256=digest(original),profiles=contexts,calibration_fixtures=[dict(lengths=b['lengths'],patches=b['patches']) for b in batches],calibration_provenance=[describe(b) for b in batches],
            calibration_scope='Independent complete calibration documents; one document per step; equal batch weight, fixed manual4',
            batch_policy='single complete document per training step',profile_policy='one complete warmcycle over allshapes then3profilecycles/context; maxrank/sample -> median/batch/factor -> equalweight mean acrossbatches; no heldout fit',
            profile_scope='phase sync inside profile times; constants represent only declared batch distribution, not arbitrary packing/length')
        request.pop('input_provenance',None)
        (out/'request.json').write_text(json.dumps(request,indent=2)+'\n');(out/'raw.json').write_text(json.dumps(gathered_raw,indent=2)+'\n')
        (out/'diagnostic_batches.json').write_text(json.dumps({k:[describe(b) for b in bs] for k,bs in diagnostic_batches.items()},indent=2)+'\n')
        env=dict(os.environ);env['PYTHONPATH']=str(snapshot)+':'+str(Path.cwd())
        subprocess.run(['/opt/cfp-workspace/envs/cfp-reference/bin/python',str(snapshot/'scripts/train_blt_research.py'),'--prepare','--profile',str(out/'request.json'),'--plans',str(out/'plans')],env=env,check=True)
        plans=[json.loads((out/'plans'/f'{mode}.json').read_text()) for mode in ('full','flat-only')]
        chosen=['-'.join((p['organizations'][0],p['global_strategy'],p['organizations'][1])) for p in plans]
        chosen=list(dict.fromkeys(chosen+['flat-replicated-flat','flat-row-flat']))
        # At most3. If full/flat-only differ, fixedrep and oldauto can be4; retain
        # requested fixedrep comparator first, with omitted oldauto stated in IDs.
        chosen=chosen[:(2 if world==8 else 3)]
        (out/'recheck_ids.json').write_text(json.dumps(chosen)+'\n');print(json.dumps(dict(output=str(out),global_profiles=gp,recheck_ids=chosen)),flush=True)
    dist.barrier();dist.destroy_process_group()
if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--compile-local',action='store_true');parser.add_argument('--reuse-global-mapping',action='store_true')
    parser.add_argument('--calibration-batches',nargs='+',default=['workloads/blt/manual_singlecal.json#calibration_single_'+str(i) for i in range(1,5)])
    main(parser.parse_args())
