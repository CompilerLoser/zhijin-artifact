"""Small CPU mathematical checks. Optional CUDA via --device cuda (Slurm only)."""
import argparse,ast,copy,dataclasses,hashlib,json
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from models.hnet_reference import HNetCore,ema_scan,StraightThroughOne
from workloads.hnet.load import load_setting

p=argparse.ArgumentParser();p.add_argument('--device',default='cpu');p.add_argument('--out',default='runs/hnet-reference-cpu/result.json');a=p.parse_args()
torch.set_num_threads(1);torch.manual_seed(710)
device=a.device
# Execute only unchanged official routing/selection definitions, not its unavailable scan imports.
source=Path('materials/hnet/hnet/modules/dc.py');tree=ast.parse(source.read_text())
names={'RoutingModuleOutput','RoutingModuleState','RoutingModule','ChunkLayer'}
module=ast.Module(body=[n for n in tree.body if isinstance(n,ast.ClassDef) and n.name in names],type_ignores=[])
ns=dict(torch=torch,nn=nn,F=F,dataclass=dataclasses.dataclass)
exec(compile(module,str(source),'exec'),ns)
core=HNetCore().to(device);official=ns['RoutingModule'](16).to(device)
x=torch.randn(19,16,device=device,requires_grad=True);lengths=[11,8]
cu=torch.tensor([0,11,19],device=device)
ours=core.route(x,lengths);ref=official(x,cu_seqlens=cu)
for u,v in zip(ours,(ref.boundary_prob,ref.boundary_mask,ref.selected_probs)):torch.testing.assert_close(u,v)
weights=torch.randn_like(ours[0]);g1=torch.autograd.grad((ours[0]*weights).sum(),(x,core.q_proj_layer.weight,core.k_proj_layer.weight),retain_graph=True)
g2=torch.autograd.grad((ref.boundary_prob*weights).sum(),(x,official.q_proj_layer.weight,official.k_proj_layer.weight))
for u,v in zip(g1,g2):torch.testing.assert_close(u,v)
chunk=ns['ChunkLayer']()(x,ours[1],cu)
torch.testing.assert_close(chunk[0],x[ours[1]])
# EMA closed-form triangular weights, with explicit document isolation.
v=torch.randn(5,3,device=device,requires_grad=True);prob=torch.tensor([.7,.6,.8,.9,.55],device=device,requires_grad=True)
y=ema_scan(v,prob,[3,2]);closed=[]
for begin,end in [(0,3),(3,5)]:
 for j in range(begin,end):
  closed.append(sum(prob[i]*v[i]*torch.prod(1-prob[i+1:j+1]) for i in range(begin,j+1)))
z=torch.stack(closed);torch.testing.assert_close(y,z)
w=torch.randn_like(y)
for u,t in zip(torch.autograd.grad((y*w).sum(),(v,prob),retain_graph=True),torch.autograd.grad((z*w).sum(),(v,prob))):torch.testing.assert_close(u,t)
# Explicit first-token clamp; it is .9999*v, not v.
torch.testing.assert_close(ema_scan(v[:1],torch.ones(1,device=device),[1]),v[:1]*.9999)
s=torch.tensor([.2,.8],device=device,requires_grad=True);torch.testing.assert_close(StraightThroughOne.apply(s),torch.ones_like(s));assert torch.equal(torch.autograd.grad(StraightThroughOne.apply(s).sum(),s)[0],torch.ones_like(s))
# Packed execution equals independent documents (including input gradients).
x=torch.randn(19,16,device=device,requires_grad=True)
r=core(x,lengths);parts=[core(t,[len(t)])['output'] for t in x.split(lengths)]
torch.testing.assert_close(r['output'],torch.cat(parts),atol=2e-6,rtol=2e-5)
gp=torch.autograd.grad(r['output'].square().sum(),x,retain_graph=True)[0]
gi=torch.autograd.grad(torch.cat(parts).square().sum(),x)[0];torch.testing.assert_close(gp,gi,atol=3e-6,rtol=2e-5)
# Causality: perturb only the final token in each doc; earlier outputs unchanged.
x2=x.detach().clone();x2[10]+=1;x2[18]-=1
r2=core(x2,lengths)['output'];keep=torch.ones(19,dtype=torch.bool,device=device);keep[[10,18]]=False
torch.testing.assert_close(r['output'][keep],r2[keep],atol=2e-6,rtol=2e-5)
# Controlled counts: constant versus alternating signs, with forced per-doc starts.
one=torch.ones(8,16,device=device);alt=one*torch.tensor([1,-1]*4,device=device)[:,None]
counts=[core(t,[4,4])['selected_counts'] for t in (one,alt)];assert counts==[[1,1],[4,4]],counts
# Real complete docs -> deterministic research hidden input, no pretrained encoder.
batch=load_setting('workloads/hnet/settings.json','calibration_4096')
ids=torch.tensor(batch['tokens'].astype('int64'),device=device)
freq=torch.arange(1,17,device=device).float()
x=(torch.sin((ids[:,None]+1)*freq[None,:]*.13)+.2*torch.cos((ids[:,None]+1)*freq[None,:]*.071)).requires_grad_()
r=core(x,batch['lengths']);task=r['output'].square().mean()
route_grads=torch.autograd.grad(task,(core.q_proj_layer.weight,core.k_proj_layer.weight),retain_graph=True)
assert all(torch.isfinite(g).all() and g.norm()>0 for g in route_grads)
loss=task+.01*r['aux_loss'];loss.backward()
assert torch.isfinite(x.grad).all()
assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in core.parameters())
result=dict(status='passed',device=device,torch=torch.__version__,scope='H-Net dynamic mathematical core only; no outer Mamba/LM/distributed/optimized scan',source_commit='3673fe1217ebeb0d1438c7c71d58d32bdd190ec2',checks=['official routing forward and q/k/input gradients','official Chunk selection','EMA closed-form forward/value/probability gradients','EMA first-p clamp','STE forward/backward','packed versus independent documents output/input gradients','within-document causality','selected counts change','real complete-byte input finite forward/all parameter gradients; task-only router gradients nonzero'],controlled_counts=counts,real=dict(setting='calibration_4096',document_ids=batch['document_ids'],lengths=batch['lengths'].tolist(),selected_counts=r['selected_counts'],loss=float(loss.detach()),aux_loss=float(r['aux_loss'].detach()),task_router_gradient_norms=[float(g.norm()) for g in route_grads]),code_sha256={str(f):hashlib.sha256(f.read_bytes()).hexdigest() for f in [Path('models/hnet_reference.py'),Path(__file__)]})
out=Path(a.out);out.parent.mkdir(parents=True,exist_ok=True);out.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
