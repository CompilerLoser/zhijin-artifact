import os,json,math
from pathlib import Path
import torch
import torch.distributed as dist
import native_cp_contiguous as native
from load_snapshot import load_setting
rank=int(os.environ['RANK']);torch.cuda.set_device(rank);dist.init_process_group('nccl',device_id=torch.device('cuda',rank))
torch.backends.cuda.matmul.allow_tf32=False
H=2;D=16;reports=[]
def zigzag(n):
 c=n//4
 return torch.cat((torch.arange(rank*c,(rank+1)*c,device='cuda'),torch.arange((3-rank)*c,(4-rank)*c,device='cuda')))
def compare(a,b):
 d=a-b;return dict(passed=bool(torch.allclose(a,b,rtol=2e-4,atol=2e-6)),max_abs=d.abs().max().item(),relative=(d.norm()/b.norm().clamp_min(1e-12)).item())
for setting_name in ('measurement_default4096','measurement_default8192'):
 data=load_setting(Path(__file__).parent/'settings_snapshot.json',setting_name);lengths=data['lengths'].tolist();N=sum(lengths)
 qdoc=torch.repeat_interleave(torch.arange(len(lengths),device='cuda'),torch.tensor(lengths,device='cuda'))
 qpos=torch.cat([torch.arange(l,device='cuda') for l in lengths])
 kdoc=torch.cat([torch.full((l//128,),i,device='cuda',dtype=torch.long) for i,l in enumerate(lengths)])
 kend=torch.cat([torch.arange(127,l,128,device='cuda') for l in lengths]);K=len(kend)
 Qp=(N+3)//4*4;Kp=(K+1+3)//4*4;sentinel=K
 torch.manual_seed(914);qfull=torch.randn(N,1,H,D,device='cuda')*.2;kfull=torch.randn(K,1,H,D,device='cuda')*.2;vfull=torch.randn_like(kfull)*.2
 qr=qfull.clone().requires_grad_();kr=kfull.clone().requires_grad_();vr=vfull.clone().requires_grad_()
 # Independent document-local oracle; early queries have a constant-zero definition.
 outs=[];qb=0;kb=0
 for l in lengths:
  m=l//128;zero=qr[qb:qb+min(l,127)]*0
  if m:
   qs=qr[qb+127:qb+l,0].transpose(0,1);ks=kr[kb:kb+m,0].transpose(0,1);vs=vr[kb:kb+m,0].transpose(0,1)
   valid=torch.arange(127,l,device='cuda')[:,None]>=torch.arange(127,l,128,device='cuda')[None]
   y=((qs@ks.transpose(-2,-1)/math.sqrt(D)).masked_fill(~valid,-torch.inf).softmax(-1)@vs).transpose(0,1)[:,None]
   outs.append(torch.cat((zero,y),0))
  else:outs.append(zero)
  qb+=l;kb+=m
 ref=torch.cat(outs);target=torch.sin(torch.arange(N*H*D,device='cuda').reshape(N,1,H,D)*.013)
 ((ref-target).square().sum()/(N*H*D)).backward()
 qids=zigzag(Qp);kids=zigzag(Kp)
 def pad(t,n):return torch.cat((t,torch.zeros((n-len(t),1,H,D),device='cuda')),0)
 q=pad(qfull,Qp)[qids].clone().requires_grad_();k=pad(kfull,Kp)[kids].clone().requires_grad_();v=pad(vfull,Kp)[kids].clone().requires_grad_()
 allowed=torch.zeros(len(qids),Kp,device='cuda',dtype=torch.bool);realq=qids<N
 allowed[realq,:K]=(qdoc[qids[realq],None]==kdoc[None])&(qpos[qids[realq],None]>=kend[None])
 has=allowed.any(-1);allowed[~has,sentinel]=True
 mask=(~allowed)[None,None]
 with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as prof:
  raw=native.AttentionFuncionWithContextParallel.apply(q,k,v,mask,0.,1/math.sqrt(D),dist.group.WORLD)
  y=raw*has[:,None,None,None]
  ((y[realq]-target[qids[realq]]).square().sum()/(N*H*D)).backward()
 torch.cuda.synchronize()
 refout=pad(ref,Qp)[qids];refq=pad(qr.grad,Qp)[qids];refk=pad(kr.grad,Kp)[kids];refv=pad(vr.grad,Kp)[kids]
 errors={name:compare(a,b) for name,a,b in [('output',y,refout),('dQ',q.grad,refq),('dK',k.grad,refk),('dV',v.grad,refv)]}
 zero_checks=dict(padded_q_grad_nonzero=int(torch.count_nonzero(q.grad[~realq])),padded_k_grad_nonzero=int(torch.count_nonzero(k.grad[kids>=K])),padded_v_grad_nonzero=int(torch.count_nonzero(v.grad[kids>=K])),no_visible_output_nonzero=int(torch.count_nonzero(y[~has])),no_visible_q_grad_nonzero=int(torch.count_nonzero(q.grad[~has])))
 comm=[dict(name=e.key,count=e.count) for e in prof.key_averages() if any(x in e.key.lower() for x in ['all_gather','allgather','reduce_scatter','reducescatter'])]
 row=dict(setting=setting_name,lengths=lengths,document_ids=data['document_ids'],token_hash=data['selected_tokens_sha256'],rank=rank,q_real=N,kv_real=K,q_padded=Qp,kv_padded=Kp,sentinel_global_kv_id=sentinel,q_ids=qids.cpu().tolist(),kv_ids=kids.cpu().tolist(),q_document_ids=qdoc.cpu().tolist(),q_document_positions=qpos.cpu().tolist(),kv_document_ids=kdoc.cpu().tolist(),kv_block_end_positions=kend.cpu().tolist(),mask_shape=list(mask.shape),mask_bool_bytes=mask.numel(),no_visible_local_queries=int((~has).sum()),errors=errors,zero_checks=zero_checks,collectives=comm,loss_denominator=N*H*D)
 reports.append(row);Path(f'rank{rank}.json').write_text(json.dumps(reports,indent=2));print('RECTANGULAR',setting_name,rank,errors,zero_checks,flush=True)
allr=[None]*2;dist.all_gather_object(allr,reports)
passed=all(all(e['passed'] for e in r['errors'].values()) and all(v==0 for v in r['zero_checks'].values()) for rows in allr for r in rows)
if rank==0:Path('result.json').write_text(json.dumps(dict(passed=passed,ranks=allr),indent=2));print('RECTANGULAR_RESULT',passed,flush=True)
dist.destroy_process_group()
