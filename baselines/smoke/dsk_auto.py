import os,copy,json,hashlib
for key in ('TORCHINDUCTOR_CACHE_DIR','TRITON_CACHE_DIR','TORCH_EXTENSIONS_DIR'):
    if key in os.environ: os.environ[key]+='/rank-'+os.environ.get('RANK','0')
from pathlib import Path
import numpy as np
import torch
import torch.distributed as dist
from autoparallel.api import AutoParallel
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import Replicate, Shard, Partial
from torch.distributed.fsdp import MixedPrecisionPolicy
from dsk_snapshot import Compressor,metadata
torch.cuda.set_device(int(os.environ['LOCAL_RANK']))
dist.init_process_group('nccl')
torch.backends.cuda.matmul.allow_tf32=False
torch.manual_seed(123)
data=Path('/opt/cfp-workspace/data/intro_motivation_20261027/processed/deepseek/calibration.npz')
with np.load(data) as z:
    offsets=z['offsets'];tokens=z['tokens']
    chosen=[i for i in range(len(offsets)-1) if 4<=offsets[i+1]-offsets[i]<=1024][:2]
    assert len(chosen)==2
    pieces=[tokens[offsets[i]:offsets[i+1]] for i in chosen]
lengths=[len(p) for p in pieces]
x=torch.sin(torch.tensor(np.concatenate(pieces),device='cuda',dtype=torch.float32)[:,None]*.001+torch.arange(32,device='cuda')[None,:]*.1)
pos,ends,ids,mask=metadata(lengths,'cpu')
class Native(Compressor):
    def forward(self,x):
        ids=torch.tensor(ids_list,device=x.device)
        mask=torch.tensor(mask_list,device=x.device)
        ep=torch.tensor(end_list,device=x.device)
        if os.environ.get('INDEX_PACKED')=='1':
            used=torch.tensor(used_list,device=x.device)
            ids=torch.tensor(inverse_list,device=x.device)
            x=x[used]
        return super().forward(x,ids,mask,ep)
ids_list=ids.tolist();mask_list=mask.tolist();end_list=pos[ends].tolist()
used,inverse=torch.unique(ids,sorted=True,return_inverse=True)
used_list=used.tolist();inverse_list=inverse.tolist()
ref=Compressor()
state=copy.deepcopy(ref.state_dict())
xr=x.detach().clone().requires_grad_()
yr=ref.reference(xr,lengths)
cot=torch.sin(torch.arange(yr.numel(),device='cuda').reshape_as(yr)*.13)
different=os.environ.get('DIFFERENT_COT')=='1'
if different:
    cot=torch.sin(torch.arange(yr.numel(),device='cuda').reshape_as(yr)*.13+dist.get_rank()*.7)
    reference_cot=sum(torch.sin(torch.arange(yr.numel(),device='cuda').reshape_as(yr)*.13+r*.7) for r in range(dist.get_world_size()))
else: reference_cot=cot
(yr*reference_cot).sum().backward()

world=dist.get_world_size();rank=dist.get_rank()
sharded=os.environ.get('SOURCE_SHARD')=='1'
mesh=init_device_mesh('cuda',(world,),mesh_dim_names=('spmd',))
if os.environ.get('SEGMENT')=='1':
    from torch.distributed._tensor.experimental import local_map
    block=(sum(lengths)+world-1)//world
    counts=[int(((ends//block)==r).sum()) for r in range(world)]
    cap=max(counts)
    packed=[]; inv=[]; masks=[]; epos=[]; validrows=[]
    for r in range(world):
        rows=torch.where(ends//block==r)[0]
        source=torch.arange(r*block-7,(r+1)*block).clamp(0,sum(lengths)-1)
        packed.append(source.tolist())
        ii=torch.zeros(cap,2,4,dtype=torch.long)
        mm=torch.zeros(cap,2,4,dtype=torch.bool);mm[:,0]=True
        ee=torch.zeros(cap,dtype=torch.long)
        ii[:len(rows)]=(ids[rows]-(r*block-7)).clamp(0,block+6)
        mm[:len(rows)]=mask[rows];ee[:len(rows)]=pos[ends[rows]]
        inv.append(ii.tolist());masks.append(mm.tolist());epos.append(ee.tolist())
        validrows.extend(range(r*cap,r*cap+len(rows)))
    @local_map(out_placements=((Shard(0),),),
               in_placements=((Shard(0),),(Replicate(),),(Replicate(),),(Replicate(),),(Replicate(),),(Shard(0),),(Shard(0),),(Shard(0),)),
               redistribute_inputs=True,device_mesh=mesh)
    def local_compress(x,kv,gate,bias,norm,ii,mm,ep):
        x=x.flatten(0,1);ii=ii.flatten(0,1);mm=mm.flatten(0,1);ep=ep.flatten()
        pv=(x@kv).reshape(-1,2,16);pg=(x@gate).reshape(-1,2,16)
        br=torch.arange(2,device=x.device)[None,:,None]
        v=pv[ii,br];z=pg[ii,br]+bias.permute(1,0,2)[None]
        prob=z.masked_fill(~mm[:,:,:,None],-torch.inf).flatten(1,2).softmax(1).reshape_as(z)
        value=(prob*v).sum((1,2))
        value=value*torch.rsqrt(value.square().mean(-1,keepdim=True)+1e-6)*norm
        angle=(ep-3)[:,None]*10000.**(-torch.arange(0,8,2,device=x.device)/8)
        a,b=value[:,-8:].reshape(-1,4,2).unbind(-1)
        rot=torch.stack((a*angle.cos()-b*angle.sin(),a*angle.sin()+b*angle.cos()),-1)
        return torch.cat((value[:,:-8],rot.flatten(1)),1).reshape(-1,cap,16)
    class Segment(Compressor):
        def forward(self,x):
            q=x if os.environ.get('HALO')=='1' else x[torch.tensor(packed,device=x.device)]
            out=local_compress(q,self.kv,self.gate,self.bias,self.norm,
                torch.tensor(inv,device=x.device),torch.tensor(masks,device=x.device),torch.tensor(epos,device=x.device))
            return out.flatten(0,1)[torch.tensor(validrows,device=x.device)]
    with torch.device('meta'): model=Segment(device='meta')
else:
    with torch.device('meta'): model=Native(device='meta')
input_shape=(world,block+7,32) if os.environ.get('HALO')=='1' else (sum(lengths),32)
with AutoParallel(model,lambda:torch.empty(input_shape,device="cuda",requires_grad=True),mesh,MixedPrecisionPolicy(param_dtype=torch.float32,reduce_dtype=torch.float32)) as ap:
    ap.add_input_constraints([(Shard(0) if sharded else Replicate(),)])
    ap.add_output_constraints([(Replicate(),)])
    placement=ap.optimize_placement()
    if dist.get_rank()==0: Path('placement.txt').write_text(str(placement))
    model=ap.apply_placement(placement)
model.to_empty(device='cuda')
from torch.distributed.tensor import distribute_tensor
with torch.no_grad():
    for name,p in model.named_parameters():
        p.copy_(distribute_tensor(state[name],mesh,p.placements))
block=(sum(lengths)+world-1)//world
lo=rank*block if sharded else 0;hi=min(sum(lengths),lo+block) if sharded else sum(lengths)
xp=x[lo:hi].detach().clone().requires_grad_()
expected_dx=xr.grad[lo:hi].clone()
del x,xr
torch.cuda.empty_cache()
class Halo(torch.autograd.Function):
    @staticmethod
    def forward(ctx, local):
        ctx.rows=local.shape[0]
        padded=torch.nn.functional.pad(local,(0,0,0,block-local.shape[0]))
        halo=torch.zeros((7,32),device=local.device,dtype=local.dtype)
        ops=[]
        if rank>0: ops.append(dist.P2POp(dist.irecv,halo,rank-1))
        tail=padded[-7:].contiguous()
        if rank<world-1: ops.append(dist.P2POp(dist.isend,tail,rank+1))
        for work in dist.batch_isend_irecv(ops):work.wait()
        return torch.cat((halo,padded)).unsqueeze(0)
    @staticmethod
    def backward(ctx, grad):
        grad=grad.squeeze(0);dx=grad[7:].clone()
        back=torch.zeros((7,32),device=grad.device,dtype=grad.dtype)
        ops=[]
        if rank<world-1:ops.append(dist.P2POp(dist.irecv,back,rank+1))
        send=grad[:7].contiguous()
        if rank>0:ops.append(dist.P2POp(dist.isend,send,rank-1))
        for work in dist.batch_isend_irecv(ops):work.wait()
        dx[-7:]+=back
        return dx[:ctx.rows]
# Explicit halo, framework compression/KV gather, backward and parameter sync
# are all inside this functional-check path.
with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU],record_shapes=True) as prof:
    yp=model(Halo.apply(xp) if os.environ.get('HALO')=='1' else xp)
    if different: dist.all_reduce(cot)
    (yp*cot).sum().backward()
    if os.environ.get('SEGMENT')=='1':
        for p in model.parameters(): dist.all_reduce(p.grad.to_local())
if rank==0:
    Path('collectives.json').write_text(json.dumps([dict(name=e.key,count=e.count,shapes=e.input_shapes) for e in prof.key_averages(group_by_input_shape=True) if any(k in e.key.lower() for k in ['allgather','all_gather','reduce','alltoall','all_to_all','send','recv'])],indent=2))
errors={}
def compare(a,b,name):
    delta=(a-b).abs().max().item()
    errors[name]=dict(max_abs=delta,relative=((a-b).norm()/b.norm().clamp_min(1e-12)).item())
    assert torch.allclose(a,b,atol=3e-5,rtol=3e-4),(name,errors[name])
compare(yp,yr,'output');compare(xp.grad,expected_dx,'input_grad')
for name,p in model.named_parameters():compare(p.grad.full_tensor(),dict(ref.named_parameters())[name].grad,name)
result=dict(consumer_contract='different rank cotangents explicitly summed before replicated-KV backward' if different else 'identical replicated cotangent',variant='segment_halo' if os.environ.get('HALO')=='1' else 'segment' if os.environ.get('SEGMENT')=='1' else 'index_packed' if os.environ.get('INDEX_PACKED')=='1' else 'native',passed=True,lengths=lengths,document_indices=chosen,data=str(data),token_sha256=hashlib.sha256(np.concatenate(pieces).tobytes()).hexdigest(),errors=errors,layout='source Shard(0), KV Replicate' if sharded else 'replicated input/output',padding='segment output padded to max count then valid rows selected; 7-row halo' if os.environ.get('SEGMENT')=='1' else 'none; complete blocks only')
print(json.dumps(result),flush=True)
if dist.get_rank()==0:Path('result.json').write_text(json.dumps(result,indent=2))
dist.destroy_process_group()
