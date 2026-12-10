import os,json,time,copy,hashlib
from pathlib import Path
import torch
import torch.distributed as dist
from frozen_compress import Compressor,metadata
from load_snapshot import load_setting
D=16;W=32
rank=int(os.environ['RANK']);world=int(os.environ['WORLD_SIZE'])
torch.cuda.set_device(rank);dist.init_process_group('nccl',device_id=torch.device('cuda',rank))
torch.backends.cuda.matmul.allow_tf32=False
dev=torch.device('cuda',rank); ledger=[]
def event(name,t,count=None):
 ledger.append(dict(name=name,bytes=int(t.numel()*t.element_size()),count=count))
def ar(t,name):
 event(name,t);dist.all_reduce(t);return t
def exchange(t,send,recv,name):
 shape=(sum(recv),)+tuple(t.shape[1:]);out=t.new_empty(shape)
 event(name,t,list(send));ledger[-1]['remote_send_bytes']=int((sum(send)-send[rank])*t[0].numel()*t.element_size()) if len(t) else 0;dist.all_to_all_single(out,t.contiguous(),recv,send);return out
class Fetch:
 def __init__(self,local,local_ids,requested,owner,label):
  # All metadata is formed and exchanged on every invocation.
  self.label=label;self.local_ids=local_ids;self.nlocal=len(local)
  order=torch.argsort(owner[requested],stable=True);self.order=order
  ids=requested[order];dest=owner[ids]
  cnt=torch.bincount(dest,minlength=world).to(torch.int64);rcnt=torch.empty_like(cnt)
  event(label+'/counts',cnt);dist.all_to_all_single(rcnt,cnt)
  self.send=cnt.cpu().tolist();self.recv=rcnt.cpu().tolist()
  req=exchange(ids,self.send,self.recv,label+'/ids')
  # local_ids sorted; repeated requests accumulate in reverse.
  self.loc=torch.searchsorted(local_ids,req)
  payload=exchange(local[self.loc],self.recv,self.send,label+'/payload')
  inv=torch.argsort(order);self.value=payload[inv].detach().requires_grad_()
 def backward(self):
  g=self.value.grad
  if g is None:g=torch.zeros_like(self.value)
  incoming=exchange(g[self.order],self.send,self.recv,self.label+'/inverse')
  result=incoming.new_zeros((self.nlocal,)+incoming.shape[1:]);result.index_add_(0,self.loc,incoming)
  return result

def compute(m,x,inv,mask,pos,sl=None):
 d=D if sl is None else sl.stop-sl.start
 cols=torch.arange(D,device=dev) if sl is None else torch.arange(sl.start,sl.stop,device=dev)
 p=x[:,:2*d].reshape(-1,2,d)
 g=x[:,2*d:].reshape(-1,2,d)
 b=torch.arange(2,device=dev)[None,:,None]
 values=p[inv,b];z=g[inv,b]+m.bias[:,:,cols].permute(1,0,2)[None]
 z=z.masked_fill(~mask[:,:,:,None],-torch.inf)
 prob=z.flatten(1,2).softmax(1).reshape_as(z)
 return (prob*values).sum((1,2))
def rotate(v,pos,cols):
 # Feature partition is pair-aligned: no partner value is remote.
 plain=(cols<D-8);nr=int(plain.sum());q=v[:,nr:]
 if q.shape[1]==0:return v
 pair=q.reshape(len(v),-1,2);a,b=pair.unbind(-1)
 freq=10000.**(-(cols[nr:][::2]-(D-8))/8)
 angle=(pos-3)[:,None]*freq
 rot=torch.stack((a*angle.cos()-b*angle.sin(),a*angle.sin()+b*angle.cos()),-1).flatten(1)
 return torch.cat((v[:,:nr],rot),1)
def bounds(n,skew=False):
 return [0,1,2,3,n] if skew else [n*r//world for r in range(world+1)]
def owner_for(n,b):
 return torch.bucketize(torch.arange(n,device=dev),torch.tensor(b[1:-1],device=dev),right=True)
def opt(m):return torch.optim.AdamW(m.parameters(),lr=1e-4,foreach=False)
def params_sum(m):
 ps=list(m.parameters());flat=torch.cat([(p.grad if p.grad is not None else torch.zeros_like(p)).flatten() for p in ps]);ar(flat,'parameter/SUM')
 at=0
 for p in ps:p.grad=flat[at:at+p.numel()].reshape_as(p).clone();at+=p.numel()
def step(mode,m,optimizer,full,lengths,skew=False,record=False):
 global ledger;ledger=[];optimizer.zero_grad(set_to_none=True)
 pos,ends,ids,mask=metadata(lengths,dev);n=len(full);k=len(ends)
 sb=bounds(n,skew);ob=bounds(k);source_owner=owner_for(n,sb)
 local_ids=torch.arange(sb[rank],sb[rank+1],device=dev)
 source=full[sb[rank]:sb[rank+1]].clone().detach().requires_grad_()
 projected=torch.cat((source@m.kv,source@m.gate),dim=1)
 # A masked slot aliases its own valid current end, so no invalid row is requested.
 ids=torch.where(mask,ids,ends[:,None,None])
 outrows=torch.arange(ob[rank],ob[rank+1],device=dev)
 if mode=='segment':rows=torch.where(source_owner[ends]==rank)[0]
 elif mode=='flat':rows=outrows
 else:rows=torch.arange(k,device=dev)
 if mode in ('replicate','feature'):needed=torch.arange(n,device=dev);inv=ids
 else:
  needed,inv=torch.unique(ids[rows],sorted=True,return_inverse=True);inv=inv.reshape(-1,2,4)
 if mode=='feature':
  # [local row, kv/gate, branch, feature] -> destination feature slices.
  d=D//world
  packed=torch.cat([projected.detach().reshape(-1,4,D)[:,:,r*d:(r+1)*d].reshape(-1,4*d) for r in range(world)],0)
  fc=torch.full((world,),len(source),device=dev,dtype=torch.int64);fr=torch.empty_like(fc)
  event('projected_feature/counts',fc);dist.all_to_all_single(fr,fc)
  fsend=fc.cpu().tolist();frecv=fr.cpu().tolist()
  x=exchange(packed,fsend,frecv,'projected_feature/payload').detach().requires_grad_()
 else:
  fetch=Fetch(projected.detach(),local_ids,needed,source_owner,'projected_source')
  x=fetch.value
 if mode=='feature':
  sl=slice(rank*(D//world),(rank+1)*(D//world));cols=torch.arange(sl.start,sl.stop,device=dev)
  u=compute(m,x,inv,mask,pos[ends],sl);stat=u.square().sum(-1,keepdim=True)
  total=ar(stat.detach().clone(),'norm/stat').requires_grad_()
  y=rotate(u*torch.rsqrt(total/D+1e-6)*m.norm[cols],pos[ends],cols)
  send=[(ob[r+1]-ob[r]) for r in range(world)];recv=[len(outrows)]*world
  packed=exchange(y.detach(),send,recv,'feature/output')
  out=torch.cat(packed.split(len(outrows)),dim=1).detach().requires_grad_()
  target=torch.sin((outrows[:,None]*D+torch.arange(D,device=dev)[None])*0.013)
  loss=((out-target)**2).sum()/(k*D);loss.backward()
  gpacked=torch.cat(out.grad.chunk(world,dim=1),dim=0)
  gy=exchange(gpacked,recv,send,'feature/output_inverse')
  y.backward(gy,retain_graph=True)
  gs=ar(total.grad.clone(),'norm/stat_inverse');stat.backward(gs)
 else:
  u=compute(m,x,inv,mask[rows],pos[ends[rows]])
  y=m.finish(u,pos[ends[rows]])
  if mode=='segment':
   output_owner=source_owner[ends];trans=Fetch(y.detach(),rows,outrows,output_owner,'output');out=trans.value
  elif mode=='replicate':out=y[outrows]
  else:out=y
  target=torch.sin((outrows[:,None]*D+torch.arange(D,device=dev)[None])*0.013)
  loss=((out-target)**2).sum()/(k*D)
  # Empty groups still execute output transfer and its inverse, then source inverse.
  loss.backward(retain_graph=(mode=='segment'))
  if mode=='segment':y.backward(trans.backward())
 if mode=='feature':
  back=exchange(x.grad,frecv,fsend,'projected_feature/inverse')
  gp=torch.cat([v.reshape(len(source),4,D//world) for v in back.split(len(source))],dim=2).reshape(len(source),4*D)
 else:gp=fetch.backward()
 # Every rank executes the same one local projection VJP, even if it owns no groups.
 projected.backward(gp)
 dx=source.grad;params_sum(m);optimizer.step()
 work=dict(source_rows=len(source),projected_rows=len(source),projection_columns=4*D,requested_rows=len(needed),blocks=len(rows),feature_columns=D//world if mode=='feature' else D,output_rows=len(outrows))
 return out.detach(),dx,copy.deepcopy(ledger),work

def compare(a,b):
 err=(a-b).abs().max().item() if a.numel() else 0.;rel=((a-b).norm()/b.norm().clamp_min(1e-12)).item()
 assert torch.allclose(a,b,rtol=2e-4,atol=2e-6),(err,rel)
 return dict(max_abs=err,relative=rel)
reports=[]
for W,D in ((32,16),(128,32)):
 for setting_name in ('measurement_default4096','measurement_default8192'):
  setting=load_setting(Path(__file__).parent/'settings_snapshot.json',setting_name);lengths=setting['lengths'].tolist();n=sum(lengths)
  torch.manual_seed(71);full=torch.randn(n,W,device=dev)*.1
  torch.manual_seed(314);base=Compressor(W,D,dev);initial=copy.deepcopy(base.state_dict())
  for skew in (False,True):
   oracle=Compressor(W,D,dev);oracle.load_state_dict(initial);oo=opt(oracle)
   rx=full.clone().requires_grad_();ry=oracle.reference(rx,lengths)
   target=torch.sin(torch.arange(ry.numel(),device=dev).reshape_as(ry)*.013)
   ((ry-target).square().mean()).backward();oo.step()
   for mode in ('replicate','feature','flat','segment'):
    m=Compressor(W,D,dev);m.load_state_dict(initial);o=opt(m)
    out,dx,comm,work=step(mode,m,o,full,lengths,skew)
    sb=bounds(n,skew);ob=bounds(len(ry));errs={'output':compare(out,ry[ob[rank]:ob[rank+1]]),'dx':compare(dx,rx.grad[sb[rank]:sb[rank+1]])}
    for (pn,p),(_,rp) in zip(m.named_parameters(),oracle.named_parameters()):errs['grad/'+pn]=compare(p.grad,rp.grad);errs['update/'+pn]=compare(p,rp)
    gathered=[None]*world;dist.all_gather_object(gathered,dict(rank=rank,errors=errs,communication=comm,work=work))
    if rank==0:reports.append(dict(width=W,dim=D,rope_dim=8,setting=setting_name,n=n,lengths=lengths,skew=skew,mode=mode,ranks=gathered));Path('checks.json').write_text(json.dumps(reports,indent=2));print('PASS',setting_name,skew,mode,flush=True)
  # Time only normal balanced external boundaries, same state and ordering policy.
  models={}
  for mode in ('replicate','feature','flat','segment'):
   m=Compressor(W,D,dev);m.load_state_dict(initial);models[mode]=(m,opt(m))
   step(mode,*models[mode],full,lengths)
  times=[]
  for window in range(3):
   modes=list(models);modes=modes if window%2==0 else modes[::-1]
   for mode in modes:
    dist.barrier();torch.cuda.synchronize();t=time.perf_counter()
    for _ in range(3):step(mode,*models[mode],full,lengths)
    torch.cuda.synchronize();ms=torch.tensor((time.perf_counter()-t)*1000/3,device=dev);dist.all_reduce(ms,op=dist.ReduceOp.MAX)
    times.append(dict(window=window,mode=mode,max_rank_ms=ms.item()))
  if rank==0:Path(str(W)+'-'+str(D)+'-'+setting_name+'-times.json').write_text(json.dumps(dict(width=W,dim=D,rope_dim=8,n=n,lengths=lengths,setting_identity={k:setting[k] for k in ('document_ids','split','selected_tokens_sha256')},times=times),indent=2));print('TIMED',setting_name,flush=True)
if rank==0:Path('PASS').write_text('four strategies, two real packs, balanced and empty-group source ranks; FP32 eager torch common kernels\n')
dist.destroy_process_group()
