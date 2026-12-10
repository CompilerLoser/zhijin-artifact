"""BLT complete WikiText bytes, fixed manual4 patches; not entropy Evaluation."""
import ast,copy,json,os,time,subprocess,socket
from pathlib import Path
import numpy as np
import torch
import torch.distributed as dist
import cfp.runtime.blt_row as rt
from models.blt_reference import BLTCore,next_byte_loss
from workloads.blt.load import load_setting
from workloads.blt.published import load_published,load_published_pack
from models.blt_configuration import research128,identity,make_research,training_budget
from workloads.blt.load import load_pack
from train_blt_research import check_pack
ROOT=Path('/opt/cfp-workspace/src/cfp_next/experment')

def fixture(n,size):return [1]+[size]*(n//size)+([n%size] if n%size else [])
def metric(a,b):
    a=a.detach().float();b=b.detach().float();e=a-b
    return dict(abs=float(e.abs().max()) if e.numel() else 0.,rel=float(e.norm())/max(float(b.norm()),1e-12),reference_norm=float(b.norm()))
def counters():return {k:dict(torch._dynamo.utils.counters[k]) for k in ['stats','aot_autograd','graph_break']}
def max_ms(start):
    torch.cuda.synchronize();t=torch.tensor((time.perf_counter()-start)*1000,device='cuda');dist.all_reduce(t,op=dist.ReduceOp.MAX);return t.item()
def make():
    torch.manual_seed(991);m=make_research().cuda();o=torch.optim.AdamW(m.parameters(),lr=.001,eps=1e-5,weight_decay=.01);return m,o


def run():
    torch.cuda.set_device(int(os.environ['LOCAL_RANK']));dist.init_process_group('nccl');torch.set_num_threads(1)
    rank=dist.get_rank();world=dist.get_world_size();job=os.environ['SLURM_JOB_ID'];snapshot=Path(os.environ['BLT_SNAPSHOT'])
    configuration=research128();config_hash=identity(configuration)
    import cfp.runtime.transport as transport
    import cfp.runtime.executor as executor
    assert Path(transport.__file__).is_relative_to(snapshot) and Path(executor.__file__).is_relative_to(snapshot)
    # Eager throughout; common transport/executor come from the inherited frozen snapshot.
    out=ROOT/'runs'/f'blt-complete-manual-{job}';out.mkdir(exist_ok=True)
    domain=dict(max_tokens=4096,max_doc_tokens=4096,max_patches=1152,max_docs=8)
    budget=training_budget(domain);memory_budget=12*1024**3
    assert budget['estimated_bytes']<memory_budget
    data=[];input_provenance=[]
    for name in ('measurement_2048','measurement_4096'):
        b=load_pack('workloads/blt/manual_fixed4.json#'+name);check_pack(b,domain)
        input_provenance.append(dict(name=name,lengths=b['lengths'],patch_counts=list(map(len,b['patches'])),documents=[{k:d[k] for k in ('document_id','text_sha256','token_sha256','source_rows','entropy_source','model_revision')} for d in b['documents']],scope=b['scope']))
        b['tokens']=torch.tensor(b['tokens'],device='cuda',dtype=torch.long);data.append(b)
    cb=load_pack('workloads/blt/manual_fixed4.json#calibration_4096');check_pack(cb,domain)
    assert not set(cb['document_ids']) & {d['document_id'] for v in input_provenance for d in v['documents']}
    cl=cb['lengths'];cp=cb['patches'];ct=torch.tensor(cb['tokens'].astype('int64'),device='cuda');ci=rt.row_ids(len(ct),'cuda')
    profiles=[];cold=[]
    max_patches=max(sum(map(len,b['patches'])) for b in data)
    combinations=[('flat','row','flat'),('grouped','row','grouped'),('flat','replicated','grouped'),('grouped','replicated','flat')]
    for enc,glob,dec in combinations:
        cm,co=make()
        assert len(cm.global_stack)==6
        assert len({p.data_ptr() for block in cm.global_stack for p in block.parameters()})==sum(len(list(block.parameters())) for block in cm.global_stack)
        torch.cuda.synchronize();start=time.perf_counter()
        rt.train_step(cm,co,ct[ci],cl,cp,(enc,dec),gradient_mode='bucket',global_strategy=glob);co.step()
        cold.append(dict(encoder=enc,global_strategy=glob,decoder=dec,warmup_ms=max_ms(start),counters=counters()))
        torch.cuda.reset_peak_memory_stats()
        r=rt.train_step(cm,co,ct[ci],cl,cp,(enc,dec),profile=True,gradient_mode='bucket',global_strategy=glob);co.step()
        rows=[None]*world;dist.all_gather_object(rows,dict(phases=r['profile_ms'],peak=torch.cuda.max_memory_allocated()))
        profiles.append(dict(encoder=enc,global_strategy=glob,decoder=dec,peak_allocated_bytes=max(v['peak'] for v in rows),max_rank_ms={k:max(v['phases'].get(k,0) for v in rows) for k in ['encoder_cross','global','global_materialize','decoder_cross']}))
    if rank==0:
        avg=lambda vals:sum(vals)/len(vals)
        gp=dict(encoder={e:avg([p['max_rank_ms']['encoder_cross'] for p in profiles if p['encoder']==e]) for e in ['flat','grouped']},
                global_materialize=avg([p['max_rank_ms']['global_materialize'] for p in profiles if p['global_strategy']=='replicated']),
                decoder={g:{d:next(p['max_rank_ms']['decoder_cross'] for p in profiles if p['global_strategy']==g and p['decoder']==d) for d in ['flat','grouped']} for g in ['row','replicated']})
        gp['global']={g:avg([p['max_rank_ms']['global'] for p in profiles if p['global_strategy']==g]) for g in ['row','replicated']}
        envelopes={g:budget['estimated_bytes'] for g in ('row','replicated')}
        request=dict(configuration=configuration,configuration_sha256=config_hash,memory_budget_bytes=memory_budget,
            global_memory_envelope_bytes=envelopes,training_budget=budget,shape_domain=domain,profile_job=int(job),mathematical_evidence_job=int(job),
            maximum_validation_patch_count=max_patches,world=world,width=configuration['width'],window=2,
            calibration_fixtures=[dict(lengths=cl,patches=cp)],global_profiles=gp,
            calibration_provenance=dict(documents=[{k:d[k] for k in ('document_id','text_sha256','token_sha256','source_rows')} for d in cb['documents']],scope=cb['scope']),
            input_provenance=input_provenance,calibration_scope='Independent complete calibration documents; fixed manual4 rule; no entropy inference',profiles=profiles)
        (out/'request.json').write_text(json.dumps(request,indent=2));env=dict(os.environ);env['PYTHONPATH']=str(snapshot)+':'+str(ROOT)
        subprocess.run(['/opt/cfp-workspace/envs/cfp-reference/bin/python',str(snapshot/'scripts/train_blt_research.py'),'--prepare','--profile',str(out/'request.json'),'--plans',str(out/'plans')],env=env,check=True)
    dist.barrier();plan=json.load(open(out/'plans/full.json'));flatplan=json.load(open(out/'plans/flat-only.json'))
    assert plan['configuration_sha256']==config_hash and plan['global_stack_layers']==6
    # Verify both real global interfaces plus selected mixed plan, deduplicated.
    chosen=(plan['organizations'][0],plan['global_strategy'],plan['organizations'][1])
    flat=(flatplan['organizations'][0],flatplan['global_strategy'],flatplan['organizations'][1])
    configs=list(dict.fromkeys([('flat','row','grouped'),('grouped','replicated','flat'),chosen,flat]));reports=[]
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
            passed=torch.cuda.max_memory_allocated()<32*1024**3 and err['logits']['abs']<3e-5 and err['loss_abs']<3e-6 and err['all_gradients']['rel']<3e-4 and all(v['abs']<3e-5 for v in list(err['parameters'].values())+list(err['updates'].values())) and err['encoder']['abs']<3e-5 and err['embedding']['abs']<3e-5
            assert r['stats']['global_layers']==6 and r['stats']['global_vjp_order']==[5,4,3,2,1,0]
            if glob=='row':assert len(r['stats']['global_halo_by_layer'])==6
            reports.append(dict(config=[enc,glob,dec],batch=batch,input_kind=b['kind'],lengths=lengths,patch_counts=list(map(len,patches)),errors=err,passed=passed,counters=counters(),forward_backward_ms=fb,stats=r['stats'],peak_allocated_bytes=torch.cuda.max_memory_allocated()))
        del m,opt,serial,ropt,full,loss,r,hs,es
    del cm,co
    result=dict(status='PASS' if all(r['passed'] for r in reports) else 'FAIL',world=world,configuration=configuration,configuration_sha256=config_hash,eps=1e-5,input_provenance=input_provenance,training_budget=budget,eager_profile_warmups=cold,reports=reports,flat_only_plan=flatplan,plan=plan,final_counters=counters(),snapshot=str(snapshot),host=socket.gethostname())
    (out/f'rank{rank}.json').write_text(json.dumps(result,indent=2));statuses=[None]*world;dist.all_gather_object(statuses,result['status'])
    if rank==0:print(out,statuses,flush=True)
    dist.destroy_process_group();assert all(v=='PASS' for v in statuses),statuses
if __name__=='__main__':run()
