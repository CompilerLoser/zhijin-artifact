"""Pinned upstream Mamba scan, isolated from optional package CUDA extensions."""
import sys,types,os
from pathlib import Path
import torch
COMMIT='a6a1dae6efbf804c9944a0c2282b437deb4886d8'
IDENTITY='mamba-chunk-scan-'+COMMIT+'-fp32-ieee-chunk64-seqidx-v1'

def load_vendor():
    root=Path(__file__).resolve().parents[1]/'third_party/mamba'
    cache=Path(os.environ.get('CFP_HNET_TRITON_CACHE','/opt/cfp-workspace/packages/hnet-triton-ieee'))/('rank'+os.environ.get('RANK','0'))
    cache.mkdir(parents=True,exist_ok=True)
    os.environ['TRITON_CACHE_DIR']=str(cache)
    os.environ['TRITON_F32_DEFAULT']='ieee'
    assert (root/'COMMIT').read_text().strip()==COMMIT
    deps=str(root.parent/'python_deps')
    if deps not in sys.path:sys.path.insert(0,deps)
    # Namespace-only package loaders bypass mamba_ssm.__init__ importing the
    # unrelated selective_scan_cuda extension. Numerical modules are unmodified.
    for name in ['mamba_ssm','mamba_ssm.ops','mamba_ssm.ops.triton','mamba_ssm.modules','mamba_ssm.distributed','mamba_ssm.utils']:
        if name not in sys.modules:
            module=types.ModuleType(name);module.__path__=[str(root/name.replace('.','/'))];sys.modules[name]=module
    return root

def official_ema(values,probabilities,lengths):
    load_vendor()
    from mamba_ssm.ops.triton.ssd_combined import mamba_chunk_scan_combined
    if not len(values):return values+probabilities.sum()*0
    assert sum(lengths)==len(values) and values.dtype==torch.float32
    p=probabilities.float().clamp(1e-4,1-1e-4)
    dt=torch.log(1/(1-p))
    x=(values/dt[:,None])[None,:,None,:]
    seq=torch.repeat_interleave(torch.arange(len(lengths),device=values.device,dtype=torch.int32),torch.tensor(lengths,device=values.device))[None]
    y=mamba_chunk_scan_combined(x,dt[None,:,None],-torch.ones(1,device=values.device),p[None,:,None,None],
        torch.ones_like(p)[None,:,None,None],chunk_size=64,seq_idx=seq)
    return y[0,:,0,:]


def mamba2_class():
    import ast
    root=load_vendor();path=root/'mamba_ssm/modules/mamba2.py'
    tree=ast.parse(path.read_text())
    # Omit only optional Hub serialization inheritance; preserve all numerical
    # imports, initialization and Mamba2 forward/backward code from pinned file.
    tree.body=[n for n in tree.body if not (isinstance(n,ast.ImportFrom) and n.module=='huggingface_hub')]
    for node in tree.body:
        if isinstance(node,ast.ClassDef) and node.name=='Mamba2':
            node.bases=[b for b in node.bases if not (isinstance(b,ast.Name) and b.id=='PyTorchModelHubMixin')]
    module=types.ModuleType('cfp_pinned_mamba2');module.__file__=str(path)
    exec(compile(ast.fix_missing_locations(tree),str(path),'exec'),module.__dict__)
    return module.Mamba2
