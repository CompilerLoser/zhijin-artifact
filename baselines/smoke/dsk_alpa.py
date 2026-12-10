import json, os, numpy as np
from pathlib import Path
import jax,jax.numpy as j
jax.config.update("jax_default_matmul_precision", "highest")
import alpa
from alpa import ShardParallel,parallelize
from alpa.shard_parallel.manual_sharding import ManualShardingOption
from alpa.shard_parallel.auto_sharding import AutoShardingOption
from alpa.device_mesh import LocalPhysicalDeviceMesh
from jax.experimental import PartitionSpec as P
z=np.load('/opt/cfp-workspace/data/intro_motivation_20261027/processed/deepseek/calibration.npz')
lengths=[int(z['offsets'][i+1]-z['offsets'][i]) for i in [1,13]]
tokens=np.concatenate([z['tokens'][z['offsets'][i]:z['offsets'][i+1]] for i in [1,13]])
n=sum(lengths);ids=[];mask=[];ep=[];start=0
for length in lengths:
    for end in range(3,length,4):
        ids.append([[max(0,start+end-(b+1)*4+1+t) for t in range(4)] for b in range(2)])
        mask.append([[end>=(b+1)*4-1]*4 for b in range(2)])
        ep.append(end)
    start+=length
ids=j.array(ids);mask=j.array(mask);ep=j.array(ep)
rng=np.random.default_rng(123)
params=tuple(j.array(a,dtype=j.float32) for a in [rng.normal(0,.02,(32,32)),rng.normal(0,.02,(32,32)),rng.normal(0,.01,(4,2,16)),np.ones(16)])
x=j.array(np.sin(tokens[:,None]*.001+np.arange(32)[None,:]*.1),dtype=j.float32)
def forward(p,x):
    kv,gate,bias,norm=p
    branch=j.arange(2)[None,:,None]
    flat_ids=(ids*2+branch).reshape(-1)
    v=(x@kv).reshape(-1,16)[flat_ids].reshape(-1,2,4,16)
    logits=(x@gate).reshape(-1,16)[flat_ids].reshape(-1,2,4,16)+bias.transpose(1,0,2)[None]
    w=jax.nn.softmax(j.where(mask[:,:,:,None],logits,-j.inf).reshape(-1,8,16),axis=1).reshape(-1,2,4,16)
    y=(w*v).sum((1,2));y=y*jax.lax.rsqrt((y*y).mean(-1,keepdims=True)+1e-6)*norm
    angle=(ep-3)[:,None]*10000.**(-j.arange(0,8,2)/8)
    pair=y[:,-8:].reshape(-1,4,2);a,b=pair[:,:,0],pair[:,:,1]
    rot=j.stack((a*j.cos(angle)-b*j.sin(angle),a*j.sin(angle)+b*j.cos(angle)),-1)
    return j.concatenate((y[:,:-8],rot.reshape(-1,8)),1)
def compute(p,x):
    def loss(p,x):
        y=forward(p,x);cot=j.sin(j.arange(y.size).reshape(y.shape)*.13)
        return (y*cot).sum(),y
    return jax.value_and_grad(loss,argnums=(0,1),has_aux=True)(p,x)
ref=jax.jit(compute)(params,x)
mesh=LocalPhysicalDeviceMesh(jax.local_devices()).get_logical_mesh((2,1))
ms=ManualShardingOption(('row','replica'),in_axis_resources=(None,P('row',None)),out_axis_resources=((None,None),(None,P('row',None))))
method=ShardParallel(devices=mesh,auto_sharding_option=AutoShardingOption(enable_auto_sharding=os.environ.get("ALPA_AUTO")=="1",force_batch_dim_to_mesh_dim=0 if os.environ.get("ALPA_AUTO")=="1" else None),manual_sharding_option=None if os.environ.get("ALPA_AUTO")=="1" else ms)
if os.environ.get('ALPA_DIAG')=='1':
    import alpa.shard_parallel.auto_sharding as solver_module
    original_solver=solver_module._call_solver_serialized_args
    def diagnostic_solver(*args,**kwargs):
        result=original_solver(*args,**kwargs)
        sv,ev,obj,status=result
        N,M,slen,follow,E,A,L,cost,comm,mem,edgecost,v=args[:12]
        offset=np.r_[0,np.cumsum(slen)]
        nodes=[dict(node=i,strategy=int(sv[i]),compute=float(cost[offset[i]+sv[i]]),communication=float(comm[offset[i]+sv[i]]),memory=float(mem[offset[i]+sv[i]])) for i in range(N)]
        edges=[];at=0
        for k,(i,jj) in enumerate(E.reshape(-1,2)):
            value=float(edgecost[at+ev[k]])
            if value>=1e12:edges.append(dict(edge=k,source=int(i),target=int(jj),cost=value))
            at+=int(slen[i]*slen[jj])
        Path('solver-diagnostic.json').write_text(json.dumps(dict(objective=obj,status=status,memory_budget=float(M),high_nodes=[n for n in nodes if n['compute']>=1e12 or n['communication']>=1e12],high_edges=edges),indent=2))
        return result
    solver_module._call_solver_serialized_args=diagnostic_solver
fn=parallelize(compute,method=method,batch_argnums=())
exe=fn.get_executable(params,x)
Path('hlo.txt').write_text(exe.get_hlo_text())
Path('sharding.txt').write_text(str(getattr(exe,'input_sharding_specs',None))+'\n'+str(getattr(exe,'output_sharding_specs',None)))
actual=fn(params,x)
errs=[]
for a,b in zip(jax.tree_util.tree_leaves(actual),jax.tree_util.tree_leaves(ref)):
    a=np.asarray(a);b=np.asarray(b);errs.append(float(np.max(np.abs(a-b))))
    np.testing.assert_allclose(a,b,rtol=3e-4,atol=3e-5)
Path('result.json').write_text(json.dumps(dict(passed=True,max_abs=errs,lengths=lengths,mode='Alpa fixed input/output shard constraints; auto search='+str(os.environ.get('ALPA_AUTO')=='1')+'; oracle unpartitioned same JAX graph'),indent=2))
print('ALPA_DSK_PASS',errs,flush=True)
