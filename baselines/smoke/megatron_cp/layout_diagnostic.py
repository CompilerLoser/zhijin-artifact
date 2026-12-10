import os,json,math,hashlib,importlib.util
from pathlib import Path
import torch
import torch.distributed as dist
rank=int(os.environ['RANK']);torch.cuda.set_device(rank)
dist.init_process_group('nccl',device_id=torch.device('cuda',rank))
from megatron.core import parallel_state as ps
from megatron.core.transformer.dot_product_attention import DotProductAttention
from megatron.core.transformer.dot_product_attention_context_parallel import AttentionFuncionWithContextParallel as Native
from megatron.core.transformer.transformer_config import TransformerConfig
from megatron.core.transformer.enums import AttnMaskType
import native_cp_contiguous as patched
ps.initialize_model_parallel(tensor_model_parallel_size=1,pipeline_model_parallel_size=1,context_parallel_size=2)
torch.backends.cuda.matmul.allow_tf32=False
cfg=TransformerConfig(num_layers=1,hidden_size=32,num_attention_heads=2,kv_channels=16,num_query_groups=2,context_parallel_size=2,attention_dropout=0.,hidden_dropout=0.,params_dtype=torch.float32,masked_softmax_fusion=False,attention_softmax_in_fp32=True)
module=DotProductAttention(cfg,1,AttnMaskType.causal,'self')
S=32;B=1;H=2;D=16;scale=1/math.sqrt(D)
torch.manual_seed(731);full=[torch.randn(S,B,H,D,device='cuda')*.2 for _ in range(3)]
ids=torch.cat((torch.arange(rank*8,(rank+1)*8,device='cuda'),torch.arange((3-rank)*8,(4-rank)*8,device='cuda')))
causal=torch.triu(torch.ones(S,S,device='cuda',dtype=torch.bool),diagonal=1)[None,None]
mask=causal[:,:,ids,:]
target=torch.cos(torch.arange(S*H*D,device='cuda').reshape(S,B,H,D)*.017)

def meta(t):return dict(shape=list(t.shape),stride=list(t.stride()),contiguous=t.is_contiguous(),dtype=str(t.dtype),numel=t.numel())
def check(a,b):
 e=a-b;return dict(passed=bool(torch.allclose(a,b,rtol=2e-4,atol=2e-6)),max_abs=e.abs().max().item(),relative=(e.norm()/b.norm().clamp_min(1e-12)).item(),actual=meta(a),reference=meta(b))
def ordinary(q,k,v):
 a,b,c=[x.permute(1,2,0,3) for x in (q,k,v)]
 return (((a@b.transpose(-2,-1))*scale).masked_fill(causal,-torch.inf).softmax(-1)@c).permute(2,0,1,3)
rq,rk,rv=[x.clone().requires_grad_() for x in full];ref=ordinary(rq,rk,rv)
((ref-target).square().sum()/(S*H*D)).backward()
reports=[];trace=[];current=''
orig_ag=dist.all_gather_into_tensor;orig_rs=dist.reduce_scatter_tensor
def ag(output,input,*args,**kwargs):
 trace.append(dict(case=current,op='all_gather_into_tensor',input=meta(input),output=meta(output)))
 return orig_ag(output,input,*args,**kwargs)
def rs(output,input,*args,**kwargs):
 trace.append(dict(case=current,op='reduce_scatter_tensor',input=meta(input),output=meta(output)))
 return orig_rs(output,input,*args,**kwargs)
dist.all_gather_into_tensor=ag;dist.reduce_scatter_tensor=rs

def run(name,kind):
 global current;current=name;trace.clear()
 ix=torch.arange(S,device='cuda') if kind=='local' else ids
 q,k,v=[x[ix].clone().requires_grad_() for x in full]
 with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU],record_shapes=True) as prof:
  if kind=='local':y=Native.apply(q,k,v,causal,0.,scale,None)
  elif kind=='original':y=module(q,k,v,mask).reshape(len(ix),B,H,D)
  else:y=patched.AttentionFuncionWithContextParallel.apply(q,k,v,mask,0.,scale,ps.get_context_parallel_group())
  ((y-target[ix]).square().sum()/(S*H*D)).backward()
 torch.cuda.synchronize()
 errors={n:check(a,b) for n,a,b in [('output',y,ref[ix]),('dQ',q.grad,rq.grad[ix]),('dK',k.grad,rk.grad[ix]),('dV',v.grad,rv.grad[ix])]}
 comm=[dict(name=e.key,count=e.count,shapes=e.input_shapes) for e in prof.key_averages(group_by_input_shape=True) if any(s in e.key.lower() for s in ['all_gather','allgather','reduce_scatter','reducescatter'])]
 result=dict(case=name,rank=rank,token_ids=ix.cpu().tolist(),inputs={n:meta(t) for n,t in [('q',q),('k',k),('v',v),('mask',causal if kind=='local' else mask)]},errors=errors,collective_calls=list(trace),profiler_collectives=comm)
 reports.append(result);Path(f'rank{rank}.json').write_text(json.dumps(reports,indent=2));print(name,rank,{k:v['passed'] for k,v in errors.items()},flush=True)
 return result
local=run('native_pg_none','local');original=run('original_megatron_cp2','original')
condition=(all(x['passed'] for x in local['errors'].values()) and any(not original['errors'][n]['passed'] for n in ['dK','dV']) and any(e['op']=='reduce_scatter_tensor' and not e['input']['contiguous'] for e in original['collective_calls']))
test=torch.tensor(int(condition),device='cuda');dist.all_reduce(test,op=dist.ReduceOp.MIN)
if test.item():run('isolated_contiguous_cp2','patched')
else:print('PATCH_NOT_TRIGGERED',rank,condition,flush=True)
dist.all_gather_into_tensor=orig_ag;dist.reduce_scatter_tensor=orig_rs
allr=[None]*2;dist.all_gather_object(allr,reports)
if rank==0:Path('result.json').write_text(json.dumps(dict(patch_triggered=bool(test.item()),ranks=allr),indent=2));print('DIAGNOSTIC_SAVED',flush=True)
ps.destroy_model_parallel();dist.destroy_process_group()
