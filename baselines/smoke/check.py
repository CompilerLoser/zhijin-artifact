import os, sys, importlib.metadata as md
kind=sys.argv[1]
for p in ['torch','jax','jaxlib','alpa','autoparallel','megatron-core']:
    try: print('VERSION',p,md.version(p),flush=True)
    except md.PackageNotFoundError: pass
if kind=='alpa':
    import alpa, jax, jax.numpy as jnp
    print('IMPORT',alpa.__file__,flush=True)
    print('DEVICES',jax.devices(),flush=True)
    assert all(d.platform=='gpu' for d in jax.devices())
    x=jnp.ones((8,8))
    print('GPU_GRAD',jax.grad(lambda x:jnp.sum(x*x))(x),flush=True)
    from functools import partial
    @partial(alpa.parallelize, method=alpa.ShardParallel(devices=jax.devices()))
    def grad(x): return alpa.grad(lambda x:jnp.sum(x*x))(x)
    y=grad(x)
    print('ALPA_SHARD_GRAD',y,flush=True)
else:
    import torch, torch.distributed as dist
    torch.cuda.set_device(int(os.environ['LOCAL_RANK']))
    dist.init_process_group('nccl')
    x=torch.ones(8,8,device='cuda',requires_grad=True)
    (x*x).sum().backward()
    print('TORCH_GPU_GRAD',x.grad.sum().item(),flush=True)
    if kind=='autoparallel':
        from autoparallel.api import AutoParallel
        from torch.distributed.device_mesh import init_device_mesh
        from torch.distributed.tensor import Shard
        from torch.distributed.fsdp import MixedPrecisionPolicy
        mesh=init_device_mesh('cuda',(2,),mesh_dim_names=('dp',))
        with torch.device('meta'): model=torch.nn.Linear(8,8,bias=False)
        with AutoParallel(model,lambda:torch.ones(8,8,device='cuda'),mesh,
                          MixedPrecisionPolicy(param_dtype=torch.float32,reduce_dtype=torch.float32)) as ap:
            ap.add_input_constraints([(Shard(0),)])
            ap.add_output_constraints([(Shard(0),)])
            placement=ap.optimize_placement()
            print('AUTO_PLACEMENT',placement,flush=True)
            model=ap.apply_placement(placement)
        model.to_empty(device='cuda')
        with torch.no_grad(): model.weight.fill_(0.125)
        y=model(torch.ones(4,8,device='cuda'))
        y.sum().backward()
        print('AUTOPARALLEL_BACKWARD',y,model.weight.grad,flush=True)
    else:
        import megatron.core
        print('IMPORT',megatron.core.__file__,flush=True)
        from megatron.core import parallel_state
        from megatron.core.tensor_parallel.mappings import copy_to_tensor_model_parallel_region
        parallel_state.initialize_model_parallel(tensor_model_parallel_size=2)
        z=copy_to_tensor_model_parallel_region(x)
        z.sum().backward()
        assert torch.allclose(x.grad,torch.full_like(x,4))
        print('MEGATRON_TP_BACKWARD_OK',flush=True)
        parallel_state.destroy_model_parallel()
    dist.destroy_process_group()
