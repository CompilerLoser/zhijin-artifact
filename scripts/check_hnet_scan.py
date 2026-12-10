import os,json,hashlib
from pathlib import Path
import torch
from models.hnet_reference import ema_scan
from models.hnet_scan import official_ema,IDENTITY
rank=int(os.environ['LOCAL_RANK']);torch.cuda.set_device(rank);torch.manual_seed(73+rank)
lengths=[1,7,65,2];n=sum(lengths)
x=torch.randn(n,16,device='cuda',requires_grad=True);p=(.1+.8*torch.rand(n,device='cuda')).requires_grad_(True)
with torch.no_grad():p[0]=1.;p[8]=1.;p[-1]=0.
y=official_ema(x,p,lengths);r=ema_scan(x,p,lengths);cot=torch.randn_like(y)
g=torch.autograd.grad(y,(x,p),cot);rg=torch.autograd.grad(r,(x,p),cot)
x64=x.detach().double().requires_grad_(True);p64=p.detach().double().requires_grad_(True)
r64=ema_scan(x64,p64,lengths);g64=torch.autograd.grad(r64,(x64,p64),cot.double())
checks=[]
for name,a,b,high in [('value',y,r,r64),('latent_gradient',g[0],rg[0],g64[0]),('probability_gradient',g[1],rg[1],g64[1])]:
 checks.append(dict(name=name,max_abs=float((a-b).abs().max()),relative_l2=float((a-b).norm()/b.norm())))
 scale=max(1.,float(high.detach().abs().max()));error64=float((a.double()-high).norm()/high.norm());abs64=float((a.double()-high).abs().max())
 checks[-1].update(relative_to_float64=error64,max_abs_to_float64=abs64,reference_max_scale=scale,relative_limit=1e-5,scaled_max_limit=1e-5*scale)
 print(json.dumps(checks[-1]),flush=True)
 assert error64<1e-5 and abs64<1e-5*scale,(name,checks[-1])
# Changing a document must not affect its successor's value or earlier outputs.
x2=x.detach().clone();x2[:8]+=10
y2=official_ema(x2,p.detach(),lengths)
torch.testing.assert_close(y2[8:],y.detach()[8:],rtol=0,atol=0)
out=Path('runs')/('hnet-scan-'+os.environ['SLURM_JOB_ID']);out.mkdir(exist_ok=True)
(out/f'rank{rank}.json').write_text(json.dumps(dict(status='PASS',kernel=IDENTITY,checks=checks,lengths=lengths,reset='exact document isolation'),indent=2))
print(json.dumps(dict(rank=rank,status='PASS',checks=checks)),flush=True)
