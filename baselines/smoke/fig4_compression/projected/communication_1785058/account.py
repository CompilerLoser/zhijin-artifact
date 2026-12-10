"""Offline application-level accounting; no new GPU execution or wire estimates."""
import json,hashlib,csv
from pathlib import Path
HERE=Path(__file__).resolve().parent
source=HERE.parent/'result-1785058/checks.json'
cases=[c for c in json.loads(source.read_text()) if c['width']==128 and c['dim']==32 and c['n']==3896 and not c['skew']]
out=[];summaries=[]
for case in cases:
 ranks=case['ranks'];mode=case['mode'];events=[]
 for r in ranks:
  rank=r['rank']
  for e in r['communication']:
   name=e['name'];is_sum=name in ('parameter/SUM','norm/stat','norm/stat_inverse')
   dtype='int64' if name.endswith(('/counts','/ids')) else 'float32';item=8 if dtype=='int64' else 4
   if name.endswith('/counts'):
    send=[1]*4;shape=[4];row_width=1
   elif is_sum:
    send=None;shape=[973,1] if name.startswith('norm/') else [16672];row_width=None
   else:
    send=e['count'];row_width=1 if name.endswith('/ids') else (32 if name.startswith('projected_feature/') else 128 if name.startswith('projected_source/') else 8 if name.startswith('feature/') else 32)
    shape=[sum(send)] if row_width==1 else [sum(send),row_width]
   assert e['bytes']==item*__import__('math').prod(shape)
   if is_sum:recv=None;outshape=shape;remote_elems=None;self_bytes=None;remote_bytes=None
   else:
    recv=[]
    for other in ranks:
     peer=next(v for v in other['communication'] if v['name']==name)
     peer_send=[1]*4 if name.endswith('/counts') else peer['count']
     recv.append(peer_send[rank])
    outshape=[sum(recv)] if row_width==1 else [sum(recv),row_width]
    remote_elems=(sum(send)-send[rank])*row_width;remote_bytes=remote_elems*item;self_bytes=send[rank]*row_width*item
    if 'remote_send_bytes' in e:assert remote_bytes==e['remote_send_bytes']
   if name.endswith(('/counts','/ids')):category='metadata'
   elif name.startswith('norm/'):category='feature_rms_sum'
   elif name.startswith('parameter/'):category='parameter_sum'
   elif name.startswith(('feature/output','output/')):category='output_conversion'
   else:category='source_projection_adjoint' if name.endswith('/inverse') else 'source_projected_value'
   events.append(dict(strategy=mode,rank=rank,event=name,category=category,api='all_reduce_SUM' if is_sum else 'all_to_all_single',call_count=1,dtype=dtype,input_shape=shape,output_shape=outshape,input_splits=send,output_splits=recv,logical_operand_elements=e['bytes']//item,logical_operand_bytes=e['bytes'],logical_remote_elements=remote_elems,logical_remote_bytes=remote_bytes,self_copy_bytes=self_bytes,nccl_wire_bytes=None,evidence='1785058 recorded event/bytes/splits; dtype+shape reconstructed from frozen source; recv splits peer-transpose'))
 # Validate all-to-all receive sizes, keeping zero remote calls and self copies explicit.
 for name in {e['event'] for e in events if e['api']=='all_to_all_single'}:
  group=[e for e in events if e['event']==name]
  assert sum(e['logical_operand_elements'] for e in group)==sum(__import__('math').prod(e['output_shape']) for e in group)
 summary=dict(strategy=mode,calls_per_rank={str(r):sum(e['rank']==r for e in events) for r in range(4)},calls_all_ranks=len(events),application_global_collectives=len(events)//4,work_per_rank=[r['work'] for r in ranks],categories={})
 for cat in sorted({e['category'] for e in events}):
  es=[e for e in events if e['category']==cat]
  summary['categories'][cat]=dict(calls=sum(e['call_count'] for e in es),logical_operand_bytes=sum(e['logical_operand_bytes'] for e in es),logical_remote_bytes=None if any(e['logical_remote_bytes'] is None for e in es) else sum(e['logical_remote_bytes'] for e in es),self_copy_bytes=None if any(e['self_copy_bytes'] is None for e in es) else sum(e['self_copy_bytes'] for e in es))
 summaries.append(summary);out.extend(events)
result=dict(source=str(source),source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),job=1785058,width=128,dim=32,n=3896,valid_kv=973,boundary='raw source row shard -> KV row shard',nccl_wire_bytes=None,events=out,summaries=summaries)
(HERE/'accounting.json').write_text(json.dumps(result,indent=2))
with (HERE/'events.csv').open('w') as f:
 writer=csv.DictWriter(f,fieldnames=out[0].keys());writer.writeheader()
 for e in out:writer.writerow({k:json.dumps(v) if isinstance(v,(list,dict)) else v for k,v in e.items()})
for s in summaries:print(s['strategy'],s['calls_per_rank'],s['categories'])
