"""Fixed PP2/two-microbatch step; delay F1 payload until B0 completes."""
import time
import numpy as np
import torch
from cfp.runtime.dsk_pipeline import stage_forward,stage_backward,send_forward,receive_forward,send_backward,receive_backward,complete
def paired_step(model,stage,spmd,width,group,pair,peer,plan,packs,total_tokens,total_targets,step_id,retain=False):
 records={};packets={};live=set();trace=[];peak=0;loss=torch.zeros((),device='cuda')
 def event(kind,micro):trace.append(dict(kind=kind,micro=micro,live=sorted(live),host_seconds=time.monotonic()))
 if stage==0:
  for micro,b in enumerate(packs):
   n=sum(b['lengths']);block=(n+width-1)//width;lo=spmd*block;hi=min(n,lo+block)
   tokens=torch.tensor(b['tokens'][lo:hi].astype(np.int64),device='cuda')
   rec=stage_forward(model,stage,tokens,b['lengths'],plan,group,(step_id,micro),total_tokens,total_targets)
   records[micro]=rec;live.add(micro);peak=max(peak,len(live));loss+=rec.objective.detach();event('F-complete',micro)
   if micro==0:packets[0]=send_forward(rec,tokens,peer,pair,total_tokens,total_targets);event('send-F',0)
   else:second_tokens=tokens
  assert records[0].core_record is not records[1].core_record and peak==2
  for micro in range(2):
   rec=records[micro];gradient=receive_backward(rec,peer,pair)
   stage_backward(model,rec,gradient);complete(packets.pop(micro));live.remove(micro);event('B-complete',micro)
   if micro==0:
    packets[1]=send_forward(records[1],second_tokens,peer,pair,total_tokens,total_targets);event('send-F',1)
   if not retain:del records[micro]
  del rec,gradient,tokens,second_tokens
 else:
  for micro in range(2):
   tokens,lengths,activation,nt,nv=receive_forward((step_id,micro),peer,pair);assert(nt,nv)==(total_tokens,total_targets)
   rec=stage_forward(model,stage,tokens,lengths,plan,group,(step_id,micro),nt,nv,activation)
   live.add(micro);peak=max(peak,len(live));loss+=rec.objective.detach();event('F-complete',micro)
   gradient=stage_backward(model,rec);complete(send_backward(rec.identity,gradient,peer,pair));live.remove(micro);event('B-complete',micro)
   if retain:records[micro]=rec
   del rec,gradient,tokens,activation
 assert not live and not packets and model.layers[0].row_record is None
 assert all(r.core_record is None for r in records.values())
 return dict(records=records,loss=loss,peak_live=peak,trace=trace,pending_packets=0,unpaired_records=0,policy='F0/F1 compute; F1 payload only after B0; no overlap claim')
