import os,json,math
from pathlib import Path
import torch
import torch.distributed as dist
rank=int(os.environ['RANK']);torch.cuda.set_device(rank)
dist.init_process_group('nccl',device_id=torch.device('cuda',rank))
from megatron.core import parallel_state as ps
from megatron.core.transformer.dot_product_attention import DotProductAttention
from megatron.core.transformer.transformer_config import TransformerConfig
from megatron.core.transformer.enums import AttnMaskType
from megatron.core.packed_seq_params import PackedSeqParams
ps.initialize_model_parallel(tensor_model_parallel_size=1,pipeline_model_parallel_size=1,context_parallel_size=2)
torch.backends.cuda.matmul.allow_tf32=False
cfg=TransformerConfig(num_layers=1,hidden_size=32,num_attention_heads=2,kv_channels=16,num_query_groups=2,context_parallel_size=2,attention_dropout=0.,hidden_dropout=0.,params_dtype=torch.float32,masked_softmax_fusion=False,attention_softmax_in_fp32=True)
module=DotProductAttention(cfg,layer_number=1,attn_mask_type=AttnMaskType.causal,attention_type='self')
S=32;B=1;H=2;D=16
torch.manual_seed(731);full=[torch.randn(S,B,H,D,device='cuda')*.2 for _ in range(3)]
ids=torch.cat((torch.arange(rank*8,(rank+1)*8,device='cuda'),torch.arange((3-rank)*8,(4-rank)*8,device='cuda')))
q,k,v=[t[ids].clone().requires_grad_() for t in full]
qr,kr,vr=[t.clone().requires_grad_() for t in full]
mask=(torch.arange(S,device='cuda')[None,:]>ids[:,None])[None,None]
qrh,krh,vrh=[x.permute(1,2,0,3) for x in (qr,kr,vr)]
scores=(qrh@krh.transpose(-2,-1))/math.sqrt(D)
causal=torch.triu(torch.ones(S,S,device='cuda',dtype=torch.bool),diagonal=1)
yref=(scores.masked_fill(causal,-torch.inf).softmax(-1)@vrh).permute(2,0,1,3).reshape(S,B,H*D)
target=torch.cos(torch.arange(S*H*D,device='cuda').reshape(S,B,H*D)*.017)
((yref-target).square().sum()/(S*H*D)).backward()
with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU],record_shapes=True) as prof:
 y=module(q,k,v,mask)
 ((y-target[ids]).square().sum()/(S*H*D)).backward()
torch.cuda.synchronize()
def check(a,b):
 e=(a-b);result=dict(max_abs=e.abs().max().item(),relative=(e.norm()/b.norm().clamp_min(1e-12)).item())
 result['passed']=bool(torch.allclose(a,b,rtol=2e-4,atol=2e-6))
 return result
errors={name:check(a,b) for name,a,b in [('output',y,yref[ids]),('dQ',q.grad,qr.grad[ids]),('dK',k.grad,kr.grad[ids]),('dV',v.grad,vr.grad[ids])]}
try:
 module(q,k,v,mask,packed_seq_params=PackedSeqParams(qkv_format='thd'))
 packed='unexpected acceptance'
except AssertionError as e:packed=str(e)
comm=[dict(name=e.key,count=e.count,shapes=e.input_shapes) for e in prof.key_averages(group_by_input_shape=True) if any(k in e.key.lower() for k in ['all_gather','allgather','reduce_scatter','reducescatter'])]
result=dict(rank=rank,token_ids=ids.cpu().tolist(),errors=errors,communication=comm,packed_rejection=packed,torch=torch.__version__,module=type(module).__module__,config=dict(sequence=S,batch=B,heads=H,head_dim=D,cp=2,tp=1,dropout=0,dtype='float32',loss_denominator=S*H*D))
allr=[None]*2;dist.all_gather_object(allr,result)
if rank==0:Path('result.json').write_text(json.dumps(allr,indent=2));print('MEGATRON_NATIVE_CP2_DIAGNOSTIC_SAVED',flush=True)
ps.destroy_model_parallel();dist.destroy_process_group()
