import os,json,math,importlib,hashlib,traceback
from pathlib import Path
import torch
import torch.distributed as dist
rank=int(os.environ['RANK']);torch.cuda.set_device(rank);dist.init_process_group('nccl',device_id=torch.device('cuda',rank))
from megatron.core import parallel_state as ps
from megatron.core.extensions.transformer_engine import TEDotProductAttention
from megatron.core.transformer.transformer_config import TransformerConfig
from megatron.core.transformer.enums import AttnMaskType
from megatron.core.packed_seq_params import PackedSeqParams
from transformer_engine.pytorch.attention.dot_product_attention.context_parallel import get_thd_partitioned_indices
backend_module=importlib.import_module('transformer_engine.pytorch.attention.dot_product_attention.dot_product_attention')
ps.initialize_model_parallel(tensor_model_parallel_size=1,pipeline_model_parallel_size=1,context_parallel_size=2)
cfg=TransformerConfig(num_layers=1,hidden_size=128,num_attention_heads=2,kv_channels=64,num_query_groups=2,context_parallel_size=2,attention_dropout=0.,hidden_dropout=0.,params_dtype=torch.bfloat16,bf16=True,masked_softmax_fusion=False)
module=TEDotProductAttention(cfg,1,AttnMaskType.causal,'self',cp_comm_type='p2p')
reports=[]
for batch,lengths in enumerate(([128,256],[192,64,128])):
 n=sum(lengths);H=2;D=64;denom=n*H*D
 cu=torch.tensor([0]+list(torch.tensor(lengths).cumsum(0).tolist()),device='cuda',dtype=torch.int32)
 ids=get_thd_partitioned_indices(cu,n,2,rank,device='cuda').long()
 expected=[];base=0
 for length in lengths:
  c=length//4;expected.extend(range(base+rank*c,base+(rank+1)*c));expected.extend(range(base+(3-rank)*c,base+(4-rank)*c));base+=length
 assert ids.cpu().tolist()==expected
 packed=PackedSeqParams(qkv_format='thd',cu_seqlens_q=cu,cu_seqlens_kv=cu,cu_seqlens_q_padded=cu,cu_seqlens_kv_padded=cu,max_seqlen_q=max(lengths),max_seqlen_kv=max(lengths),pad_between_seqs=False)
 torch.manual_seed(733+batch);full=[(torch.randn(n,H,D,device='cuda')*.2).to(torch.bfloat16) for _ in range(3)]
 q,k,v=[t[ids].clone().requires_grad_() for t in full];qr,kr,vr=[t.clone().requires_grad_() for t in full]
 refs=[];base=0
 for length in lengths:
  a,b,c=[t[base:base+length].float().transpose(0,1) for t in (qr,kr,vr)]
  mask=torch.triu(torch.ones(length,length,device='cuda',dtype=torch.bool),1)
  z=(a@b.transpose(-2,-1))/math.sqrt(D)
  refs.append((z.masked_fill(mask,-torch.inf).softmax(-1)@c).transpose(0,1).to(torch.bfloat16));base+=length
 ref=torch.cat(refs)
 target=torch.cos(torch.arange(n*H*D,device='cuda').reshape(n,H,D)*.017)
 ((ref.float()-target).square().sum()/denom).backward()
 result=dict(batch=batch,lengths=lengths,rank=rank,global_cu_seqlens=cu.cpu().tolist(),local_cu_seqlens=(cu//2).cpu().tolist(),token_ids=ids.cpu().tolist(),layout='thd dual-chunk-swap per document',padding=0,local_tokens=len(ids),dtype='bf16',head_dim=D,heads=H,loss_denominator=denom,rtol=.03,output_atol=.002,gradient_atol=.002/denom)
 # Save full contract even if the backend raises.
 Path(f'contract-{batch}-rank{rank}.json').write_text(json.dumps(result,indent=2))
 try:
  with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU],record_shapes=True) as prof:
   y=module(q,k,v,None,AttnMaskType.causal,packed_seq_params=packed).reshape(len(ids),H,D)
   ((y.float()-target[ids]).square().sum()/denom).backward()
  torch.cuda.synchronize()
  errors={}
  for name,a,b in [('output',y,ref[ids]),('dQ',q.grad,qr.grad[ids]),('dK',k.grad,kr.grad[ids]),('dV',v.grad,vr.grad[ids])]:
   a=a.float();b=b.float();d=a-b;atol=.002 if name=='output' else .002/denom
   errors[name]=dict(passed=bool(torch.allclose(a,b,rtol=.03,atol=atol)),max_abs=d.abs().max().item(),relative=(d.norm()/b.norm().clamp_min(1e-12)).item(),atol=atol)
  result['errors']=errors
  result['collectives']=[dict(name=e.key,count=e.count) for e in prof.key_averages() if any(x in e.key.lower() for x in ['send','recv','all_gather','reduce_scatter'])]
 except Exception as e:
  result['error']=repr(e);result['traceback']=traceback.format_exc()
 result['backend']={k:str(v) for k,v in backend_module._attention_backends.items()}
 reports.append(result);Path(f'rank{rank}.json').write_text(json.dumps(reports,indent=2));print('TE_PACKED_RESULT',batch,rank,result.get('error',result.get('errors')),flush=True)
 if 'error' in result:break
allr=[None]*2;dist.all_gather_object(allr,reports)
if rank==0:
 sources={}
 for mod in [backend_module,importlib.import_module(TEDotProductAttention.__module__),importlib.import_module('transformer_engine.pytorch.attention.dot_product_attention.context_parallel')]:
  p=Path(mod.__file__);sources[str(p)]=hashlib.sha256(p.read_bytes()).hexdigest()
 Path('result.json').write_text(json.dumps(dict(ranks=allr,source_sha256=sources,torch=torch.__version__,cudnn=torch.backends.cudnn.version(),gpu=torch.cuda.get_device_name(),passed=all(len(rs)==2 and all('error' not in r and all(e['passed'] for e in r['errors'].values()) for r in rs) for rs in allr)),indent=2))
ps.destroy_model_parallel();dist.destroy_process_group()
