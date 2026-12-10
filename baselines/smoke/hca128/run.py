import os,json,time,copy,hashlib
from pathlib import Path
import torch
import torch.distributed as dist
from hca import HCA128 as Compressor,metadata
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
 pos,ends,ids=metadata(lengths,dev);n=len(full);k=len(ends)
 sb=bounds(n,skew);ob=bounds(k);source_owner=owner_for(n,sb)
 local_ids=torch.arange(sb[rank],sb[rank+1],device=dev)
 source=full[sb[rank]:sb[rank+1]].clone().detach().requires_grad_()
 projected=m.project(source)
 outrows=torch.arange(ob[rank],ob[rank+1],device=dev)
 rows=torch.where(source_owner[ends]==rank)[0] if mode=='segment' else outrows
 needed,inv=torch.unique(ids[rows],sorted=True,return_inverse=True);inv=inv.reshape(-1,128)
 fetch=Fetch(projected.detach(),local_ids,needed,source_owner,'projected_source')
 y=m.pool(fetch.value,inv,pos[ends[rows]]-127)
 if mode=='segment':
  trans=Fetch(y.detach(),rows,outrows,source_owner[ends],'output');out=trans.value
 else:out=y
 target=torch.sin((outrows[:,None]*D+torch.arange(D,device=dev)[None])*0.013)
 loss=((out-target)**2).sum()/(k*D);loss.backward()
 if mode=='segment':y.backward(trans.backward())
 projected.backward(fetch.backward());dx=source.grad;params_sum(m);optimizer.step()
 work=dict(source_rows=len(source),projected_rows=len(source),projection_columns=2*D,requested_rows=len(needed),blocks=len(rows),output_rows=len(outrows))
 return out.detach(),dx,copy.deepcopy(ledger),work

def compare(a,b):
 err=(a-b).abs().max().item() if a.numel() else 0.;rel=((a-b).norm()/b.norm().clamp_min(1e-12)).item()
 assert torch.allclose(a,b,rtol=2e-4,atol=2e-6),(err,rel)
 return dict(max_abs=err,relative=rel)
reports=[]
for W,D in ((128,32),):
 for setting_name in ('calibration_default4096','measurement_default8192'):
  setting=load_setting(Path(__file__).parent/'settings_snapshot.json',setting_name);lengths=setting['lengths'].tolist();n=sum(lengths)
  torch.manual_seed(71);full=torch.randn(n,W,device=dev)*.1
  torch.manual_seed(314);base=Compressor(W,D,dev);initial=copy.deepcopy(base.state_dict())
  for skew in (False,True):
   oracle=Compressor(W,D,dev);oracle.load_state_dict(initial);oo=opt(oracle)
   rx=full.clone().requires_grad_();ry=oracle.reference(rx,lengths)
   target=torch.sin(torch.arange(ry.numel(),device=dev).reshape_as(ry)*.013)
   ((ry-target).square().mean()).backward();oo.step()
   offset=0
   for length in lengths:
    assert torch.count_nonzero(rx.grad[offset+length//128*128:offset+length])==0
    offset+=length
   for mode in ('flat','segment'):
    m=Compressor(W,D,dev);m.load_state_dict(initial);o=opt(m)
    out,dx,comm,work=step(mode,m,o,full,lengths,skew)
    sb=bounds(n,skew);ob=bounds(len(ry));errs={'output':compare(out,ry[ob[rank]:ob[rank+1]]),'dx':compare(dx,rx.grad[sb[rank]:sb[rank+1]])}
    for (pn,p),(_,rp) in zip(m.named_parameters(),oracle.named_parameters()):errs['grad/'+pn]=compare(p.grad,rp.grad);errs['update/'+pn]=compare(p,rp)
    gathered=[None]*world;dist.all_gather_object(gathered,dict(rank=rank,errors=errs,communication=comm,work=work))
    if rank==0:reports.append(dict(width=W,dim=D,rope_dim=16,setting=setting_name,n=n,lengths=lengths,skew=skew,mode=mode,ranks=gathered));Path('checks.json').write_text(json.dumps(reports,indent=2));print('PASS',setting_name,skew,mode,flush=True)
  # Time only normal balanced external boundaries, same state and ordering policy.
  models={}
  for mode in ('flat','segment'):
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
  if rank==0:Path(str(W)+'-'+str(D)+'-'+setting_name+'-times.json').write_text(json.dumps(dict(width=W,dim=D,rope_dim=16,n=n,lengths=lengths,setting_identity={k:setting[k] for k in ('document_ids','split','selected_tokens_sha256')},times=times),indent=2));print('TIMED',setting_name,flush=True)
if rank==0:Path('PASS').write_text('HCA128 flat/segment, two real packs, balanced and empty-group source ranks; FP32 eager torch common kernels\n')
dist.destroy_process_group()
