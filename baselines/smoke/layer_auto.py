import os,sys,json,copy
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
R=Path('/opt/cfp-workspace')
sys.path.insert(0,str(R/'src/cfp_next/prototype/experiments/layer_bench_20261028'))
from deepseek_autoparallel import DeepSeekAutoParallelLayer
from deepseek_layer_spec import hash_table
torch.cuda.set_device(int(os.environ['LOCAL_RANK']));dist.init_process_group('nccl')
torch.backends.cuda.matmul.allow_tf32=False
rank=dist.get_rank();world=dist.get_world_size()
c=json.loads((R/'qualification/deepseek-port-reference/metadata.json').read_text())['configuration']
c.update(experts=8,active_experts=2,vocab_size=129280,compute_dtype='float32')
lengths=[31,37];n=sum(lengths)
with np.load(R/'data/intro_motivation_20261027/processed/deepseek/calibration.npz') as z:
    tokens=np.concatenate([z['tokens'][z['offsets'][i]:z['offsets'][i]+l] for i,l in zip([1,13],lengths)])
if os.environ.get('SETTING'):
    sys.path.insert(0,str(R/'src/cfp_next/experment'))
    from workloads.dsk.load import load_setting
    setting=load_setting(R/'src/cfp_next/experment/workloads/dsk/settings.json',os.environ['SETTING'])
    tokens=setting['tokens'];lengths=setting['lengths'].tolist();n=len(tokens)
counts=np.bincount(hash_table(c)[tokens].reshape(-1),minlength=8)
capacity=int(counts.max())
Layer=DeepSeekAutoParallelLayer
t=torch.tensor(tokens.tolist(),device='cuda',dtype=torch.int64)
starts=torch.tensor(np.isin(np.arange(n),np.cumsum([0]+lengths[:-1])),device='cuda')
ref=Layer(c,lengths,'O',capacity=capacity,device='cuda').initialize(314)
state=copy.deepcopy(ref.state_dict())
torch.manual_seed(71);x=torch.randn(n,c['hc_mult'],c['width'],device='cuda')*.1
rx=x.clone().requires_grad_();ry,rkl,overflow=ref(rx,t,starts)
assert overflow.item()==0
cot=torch.sin(torch.arange(ry.numel(),device='cuda').reshape_as(ry)*.01)
((ry*cot).sum()/ry.numel()+rkl.mean()).backward()
mesh=init_device_mesh('cuda',(world,),mesh_dim_names=('row',))
if os.environ.get('LAYER_SEGMENT')=='1':
    from segment_layer import make_segment_class
    Candidate=make_segment_class(Layer,c,lengths,mesh)
else:Candidate=Layer
with torch.device('meta'):m=Candidate(c,lengths,'O',capacity=capacity,device='meta')
print('TRACE',flush=True)
with AutoParallel(m,lambda:(torch.empty((n,c['hc_mult'],c['width']),device='cuda',requires_grad=True),torch.empty((n,),device='cuda',dtype=torch.int64),torch.empty((n,),device='cuda',dtype=torch.bool)),mesh,MixedPrecisionPolicy(param_dtype=torch.float32,reduce_dtype=torch.float32)) as ap:
    ap.add_input_constraints([(Shard(0),),(Replicate(),),(Replicate(),)])
    ap.add_output_constraints([(Replicate(),)]*3)
    print('OPTIMIZE',flush=True)
    plan=ap.optimize_placement()
    if rank==0:Path('placement.txt').write_text(str(plan))
    m=ap.apply_placement(plan)
m.to_empty(device='cuda')
with torch.no_grad():
    for name,p in [*m.named_parameters(),*m.named_buffers()]:
        value=state[name]
        p.copy_(distribute_tensor(value,mesh,p.placements) if isinstance(p,DTensor) else value)
block=(n+world-1)//world;lo=rank*block;hi=min(n,lo+block)
xp=x[lo:hi].clone().requires_grad_()
expected_dx=rx.grad[lo:hi].clone()
del x,rx
print('EXECUTE',flush=True)
with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU],record_shapes=True) as prof:
    y,kl,overflow=m(xp,t,starts)
    assert overflow.item()==0
    ((y*cot).sum()/y.numel()+kl.mean()).backward()
    if os.environ.get('LAYER_SEGMENT')=='1':
        for name,p in m.named_parameters():
            if '__compress__' in name:dist.all_reduce(p.grad.to_local())
if rank==0:
    Path('collectives.json').write_text(json.dumps([dict(name=e.key,count=e.count,shapes=e.input_shapes) for e in prof.key_averages(group_by_input_shape=True) if any(k in e.key.lower() for k in ['all_gather','allgather','all_reduce','allreduce','reduce_scatter','send','recv','halo'])],indent=2))
errors={}
def check(a,b,name):
    if isinstance(a,DTensor):a=a.full_tensor()
    if a is None:a=torch.zeros_like(b)
    if b is None:b=torch.zeros_like(a)
    delta=(a-b).abs().max().item();rel=((a-b).norm()/b.norm().clamp_min(1e-12)).item()
    errors[name]=dict(max_abs=delta,relative=rel)
    assert torch.allclose(a,b,rtol=1e-3,atol=2e-5),(name,delta,rel)
check(y,ry,'output');check(kl,rkl,'kl');check(xp.grad,expected_dx,'input_grad')
for name,p in m.named_parameters():check(p.grad,dict(ref.named_parameters())[name].grad,name)
out=dict(passed=True,variant='full_segment' if os.environ.get('LAYER_SEGMENT')=='1' else 'full_native',configuration=c,lengths=lengths,document_indices=None if os.environ.get('SETTING') else [1,13],setting_identity={k:setting[k] for k in ('document_ids','split','selected_tokens_sha256')} if os.environ.get('SETTING') else None,input=os.environ.get('SETTING','first31/37 token prefixes')+'; synthetic layer-entry activations',capacity=capacity,errors=errors,layout='source row shard; output and KL replicate')
if rank==0:Path('result.json').write_text(json.dumps(out,indent=2))
print('FULL_LAYER_PASS',len(errors),flush=True)
dist.destroy_process_group()
