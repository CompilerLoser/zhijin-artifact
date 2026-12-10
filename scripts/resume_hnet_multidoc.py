"""Local artifact warmup BEFORE process-group init, then unchanged numerical check."""
import os,time,runpy
from pathlib import Path
import torch
from models.hnet_research import ResearchByteHNet
from workloads.hnet.load import load_setting
rank=int(os.environ['RANK']);torch.cuda.set_device(int(os.environ['LOCAL_RANK']));torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False
root=Path(os.environ['CFP_HNET_SNAPSHOT']);start=time.perf_counter()
def phase(message):
 torch.cuda.synchronize();print(f'rank={rank} elapsed_seconds={time.perf_counter()-start:.3f} {message}',flush=True)
assert not torch.distributed.is_initialized();torch.manual_seed(52);model=ResearchByteHNet().cuda()
for name in ['measurement_fourdoc_0','measurement_fourdoc_1']:
 b=load_setting(root/'workloads/hnet/multidoc_settings.json',name);tokens=torch.tensor(b['tokens'].astype('int64'),device='cuda');lengths=b['lengths'].tolist();model.zero_grad(set_to_none=True)
 phase('local_warm_forward_begin '+name);a=model(tokens,lengths);phase('local_warm_forward_end '+name)
 phase('local_warm_backward_begin '+name);a['loss'].backward();phase('local_warm_backward_end '+name)
 assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
 del a
phase('local_warm_complete_before_any_collective');del model,tokens;torch.cuda.empty_cache()
assert not torch.distributed.is_initialized()
runpy.run_path(str(root/'scripts/check_hnet_multidoc.py'),run_name='__main__')
