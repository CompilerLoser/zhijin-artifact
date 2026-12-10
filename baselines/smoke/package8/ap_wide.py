import os,sys,json,copy,time,subprocess
from pathlib import Path
for k in ('TORCHINDUCTOR_CACHE_DIR','TRITON_CACHE_DIR','TORCH_EXTENSIONS_DIR'):
    os.environ[k]+='/rank-'+os.environ['RANK']
import numpy as np
import torch
import torch.distributed as dist
from torch.distributed.tensor import Replicate,Shard,DTensor,distribute_tensor
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import MixedPrecisionPolicy
from autoparallel.api import AutoParallel
from autoparallel.compile import autoparallel_backend
from autoparallel.cost_models.nccl_cost_model import NCCLTopoConfig,GpuArch
from autoparallel.cost_models.collective_runtime_estimation import set_nccl_topo_config
R=Path('/opt/cfp-workspace')


from deepseek_autoparallel import DeepSeekAutoParallelLayer as Layer
from deepseek_layer_spec import hash_table
from load_snapshot import load_setting
from config_adapter import config,identity,HERE
from segment_dynamic import make_dynamic_segment_class
torch.cuda.set_device(int(os.environ['LOCAL_RANK']));dist.init_process_group('nccl')
torch.backends.cuda.matmul.allow_tf32=False
rank=dist.get_rank();world=dist.get_world_size()
setting=load_setting(HERE/'settings_snapshot.json','measurement_default4096')
lengths=setting['lengths'].tolist();n=len(setting['tokens']);assert n%world==0
block=n//world;lo=rank*block;hi=lo+block
c=config('wide128')
capacity=int(np.bincount(hash_table(c)[setting['tokens']].reshape(-1),minlength=8).max())
mesh=init_device_mesh('cuda',(world,),mesh_dim_names=('row',))
# Small observed collective point; not a general topology calibration.
probe=torch.ones(1024*1024,device='cuda')
for _ in range(3):dist.all_reduce(probe)
torch.cuda.synchronize();begin=time.perf_counter()
for _ in range(5):dist.all_reduce(probe)
torch.cuda.synchronize()
sec=torch.tensor((time.perf_counter()-begin)/5,device='cuda')
dist.all_reduce(sec,op=dist.ReduceOp.MAX)
bw=probe.numel()*4*2*(world-1)/world/sec.item()/1e9
del probe
bw=float(os.environ.get('FIXED_BW',bw))
topo=NCCLTopoConfig(GpuArch.AMPERE,num_nodes=1,gpus_per_node=4,bw_intra=bw,bw_inter=0.,has_nvswitch=False)
set_nccl_topo_config(topo)
if rank==0:
    Path('topology.txt').write_text(subprocess.check_output(['nvidia-smi','topo','-m'],text=True)+f'\nobserved 4MiB allreduce bus GB/s={bw}; seconds={sec.item()}\n{topo}\nLIMIT: API still hardcodes NVLink intra latency; bandwidth is one observed point, not calibrated PCIe model.')
ref=Layer(c,lengths,'O',capacity=capacity,device='cuda').initialize(314)
initial=copy.deepcopy(ref.state_dict())
torch.manual_seed(71);base=torch.randn(n,c['hc_mult'],c['width'],device='cuda')*.1
offsets=np.r_[0,np.cumsum(lengths)]
reverse=np.concatenate([np.arange(offsets[i],offsets[i+1]) for i in range(len(lengths)-1,-1,-1)])
batches=[dict(lengths=lengths,tokens=setting['tokens'].copy(),x=base[lo:hi].clone(),full=base),
         dict(lengths=list(reversed(lengths)),tokens=setting['tokens'][reverse].copy(),x=base[torch.tensor(reverse,device='cuda')][lo:hi].clone(),full=base[torch.tensor(reverse,device='cuda')])]
def inputs(batch):
    # Token/starts preparation and host->device copies remain in step scope.
    t=torch.tensor(batch['tokens'].astype(np.int64),device='cuda')
    starts=torch.tensor(np.isin(np.arange(n),np.cumsum([0]+batch['lengths'][:-1])),device='cuda')
    return batch['x'].clone().requires_grad_(),t,starts
def restore(model):
    with torch.no_grad():
        for name,p in [*model.named_parameters(),*model.named_buffers()]:
            src=initial[name]
            p.copy_(distribute_tensor(src,mesh,p.placements) if isinstance(p,DTensor) else src)
def optimizer(model):
    return torch.optim.AdamW(model.parameters(),lr=1e-4,betas=(.9,.999),eps=1e-8,weight_decay=.01,foreach=False)
models={};executors={};opts={};prep={};checks=[];stage_windows={}
def compare(a,b,label):
    if isinstance(a,DTensor):a=a.full_tensor()
    if a is None:a=torch.zeros_like(b)
    if b is None:b=torch.zeros_like(a)
    err=(a-b).abs().max().item();rel=((a-b).norm()/b.norm().clamp_min(1e-12)).item()
    assert torch.allclose(a,b,rtol=1e-3,atol=2e-5),(label,err,rel)
    return dict(name=label,max_abs=err,relative=rel)
def step(mode,batch):
    m=models[mode];opt=opts[mode];opt.zero_grad(set_to_none=True)
    x,t,starts=inputs(batch)
    y,kl,overflow=executors[mode](x,t,starts)
    loss=y.square().sum()/(n*c['hc_mult']*c['width'])+kl.sum()/n
    loss.backward()
    if mode=='segment':
        for name,p in m.named_parameters():
            if '__compress__' in name:dist.all_reduce(p.grad.to_local())
    opt.step()
    return x,y,kl,overflow,loss
for mode in ('native','segment'):
    start=time.perf_counter()
    Candidate=Layer if mode=='native' else make_dynamic_segment_class(Layer,c,lengths,mesh)
    with torch.device('meta'):m=Candidate(c,lengths,'O',capacity=capacity,device='meta')
    print('TRACE',mode,flush=True)
    with AutoParallel(m,lambda:(torch.empty((n,c['hc_mult'],c['width']),device='cuda',requires_grad=True),torch.empty((n,),device='cuda',dtype=torch.int64),torch.empty((n,),device='cuda',dtype=torch.bool)),mesh,MixedPrecisionPolicy(param_dtype=torch.float32,reduce_dtype=torch.float32),cost_model=topo) as ap:
        ap.add_input_constraints([(Shard(0),),(Replicate(),),(Replicate(),)])
        ap.add_output_constraints([(Shard(0),),(Shard(0),),(Replicate(),)])
        plan=ap.optimize_placement()
        if rank==0:Path(mode+'-placement.txt').write_text(str(plan))
        m=ap.apply_placement(plan)
    m.to_empty(device='cuda');restore(m)
    models[mode]=m;opts[mode]=optimizer(m)
    executors[mode]=torch.compile(m,backend=autoparallel_backend(enable_ac=False))
    prep[mode]=dict(planning_seconds=time.perf_counter()-start)
    ref.load_state_dict(initial);ropt=optimizer(ref)
    for bi,batch in enumerate(batches):
        ropt.zero_grad(set_to_none=True)
        rx=batch['full'].clone().requires_grad_();_,t,starts=inputs(batch)
        ry,rkl,rov=ref(rx,t,starts)
        rloss=ry.square().sum()/ry.numel()+rkl.sum()/n
        rloss.backward();ropt.step()
        start=time.perf_counter()
        x,y,kl,ov,loss=step(mode,batch)
        torch.cuda.synchronize()
        prep[mode]['first_step_seconds' if bi==0 else 'reversed_step_seconds']=time.perf_counter()-start
        assert ov.item()==0 and rov.item()==0
        errs=[compare(y,ry[lo:hi],'output'),compare(kl,rkl[lo:hi],'kl'),compare(x.grad,rx.grad[lo:hi],'input_grad')]
        for name,p in m.named_parameters():
            rp=dict(ref.named_parameters())[name]
            errs.append(compare(p.grad,rp.grad,'grad:'+name))
            errs.append(compare(p,rp,'updated:'+name))
        from torch._dynamo.utils import counters
        checks.append(dict(mode=mode,batch=bi,errors=errs,compile_counters={k:dict(v) for k,v in counters.items()}))
        print('UPDATE_PASS',mode,bi,flush=True)
        if rank==0:Path('progress.json').write_text(json.dumps(dict(preparation=prep,checks=checks),indent=2,default=str))
    torch.cuda.synchronize()
    path_times=[]
    for window in range(2):
        dist.barrier();begin=time.perf_counter()
        for b in batches:step(mode,b)
        torch.cuda.synchronize()
        ms=torch.tensor((time.perf_counter()-begin)*500,device='cuda')
        dist.all_reduce(ms,op=dist.ReduceOp.MAX);path_times.append(ms.item())
    stage_windows[mode]=path_times
    if rank==0:Path(mode+'-stage.json').write_text(json.dumps(dict(configuration=c,configuration_sha256=identity(c),preparation=prep,checks=checks,stage_windows=stage_windows),indent=2,default=str))
# Restore equal states before small alternating timing windows.
for mode in models:
    restore(models[mode]);opts[mode]=optimizer(models[mode])
    for bi in range(2):step(mode,batches[bi])
torch.cuda.synchronize()
timings=[]
for window in range(3):
    order=('native','segment') if window%2==0 else ('segment','native')
    for mode in order:
        dist.barrier();torch.cuda.synchronize();start=time.perf_counter()
        for bi in range(2):step(mode,batches[bi])
        torch.cuda.synchronize()
        ms=torch.tensor((time.perf_counter()-start)*1000/2,device='cuda')
        dist.all_reduce(ms,op=dist.ReduceOp.MAX)
        timings.append(dict(window=window,mode=mode,max_rank_step_ms=ms.item()))
for mode in models:
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU],record_shapes=True) as prof:
        step(mode,batches[0])
    if rank==0:Path(mode+'-collectives.json').write_text(json.dumps([dict(name=e.key,count=e.count,shapes=e.input_shapes) for e in prof.key_averages(group_by_input_shape=True) if any(k in e.key.lower() for k in ['all_gather','allgather','all_reduce','allreduce','reduce_scatter','send','recv','halo'])],indent=2))
if rank==0:
    from torch._dynamo.utils import counters
    Path('result.json').write_text(json.dumps(dict(passed=True,lengths=lengths,setting_identity={k:setting[k] for k in ('document_ids','split','selected_tokens_sha256')},configuration=c,configuration_sha256=identity(c),capacity=capacity,preparation=prep,checks=checks,timings=timings,compile_counters={k:dict(v) for k,v in counters.items()},topology=str(topo),scope='inputs/starts copies, dynamic group metadata, halo, layer forward/backward, explicit compressor grad sums, AdamW; excludes dataset disk load, offline capacity calculation, planning and compilation'),indent=2,default=str))
print('TRAIN_STEP_PASS',flush=True)
dist.destroy_process_group()
