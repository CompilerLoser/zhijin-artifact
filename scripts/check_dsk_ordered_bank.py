import os,json,time,statistics,gc
from pathlib import Path
import numpy as np
import torch
import torch.distributed as dist
from scripts.bench_dsk_local import setup,compare,ROOT
from scripts.check_dsk_lm import batches
from scripts.dsk_pipeline_inputs import load_settings
from models.dsk_layer import ReferenceLayer,LayerCompressor
from models.dsk_hca import HCAReference
from models.dsk_row import reduce_gradients
from models.dsk_compress import metadata
from cfp.runtime import dsk_projected as csa,dsk_projected_hca as hca
def run():
 rank,world,c,out=setup('dsk-ordered-bank');assert world==4
 packs=batches();checks=[];details=[]
 for ratio in [4,128]:
  cls=ReferenceLayer if ratio==4 else HCAReference;model=cls(c,packs[0]['lengths'],'O',device='cuda').initialize(314);ref=cls(c,packs[0]['lengths'],'O',device='cuda').initialize(314)
  names=['attention__compress__'+s for s in ['kv','gate','bias','norm']];params=[model.p[n] for n in names];rparams=[ref.p[n] for n in names]
  opt=torch.optim.AdamW(params,lr=1e-4,eps=1e-8);ropt=torch.optim.AdamW(rparams,lr=1e-4,eps=1e-8)
  cases=[('flat',packs[0]['lengths'],True),('grouped',packs[1]['lengths'],True)]
  if ratio==128:cases.append(('grouped',[packs[1]['lengths'][0]],False))
  for i,(strategy,lengths,update) in enumerate(cases):
   n=sum(lengths);block=(n+world-1)//world;lo=rank*block;hi=min(n,lo+block)
   model.bind_lengths(lengths);ref.bind_lengths(lengths);torch.manual_seed(71+i);full=torch.randn(n,c['width'],device='cuda')*.1;rx=full.clone().requires_grad_()
   opt.zero_grad(set_to_none=True);ropt.zero_grad(set_to_none=True)
   runtime=csa if ratio==4 else hca;adapter=LayerCompressor(model,'attention__compress__',c['head_dim']) if ratio==4 else model
   rec=runtime.forward(adapter,full[lo:hi],lengths,strategy,bank_policy='ordered')
   if ratio==4:
    expected,reference_ends=ref.compress('attention__compress__',rx,metadata(lengths,'cuda')[0])
    valid=reference_ends<n
    logical_ends=reference_ends[valid]
    assert torch.equal(logical_ends,rec.ends), 'Reference valid block IDs must equal runtime IDs'
    positions=metadata(lengths,'cuda')[0]
    assert torch.equal(positions[logical_ends]-3,positions[rec.ends]-3)
    assert torch.equal(ref.frequency,model.frequency)
    expected=expected[valid]
   else:
    expected,logical_ends=ref.reference_compression(rx)
    assert torch.equal(logical_ends,rec.ends)
    assert torch.equal(ref.frequency,model.frequency)
   cot=torch.cos(torch.arange(expected.numel(),device='cuda').reshape_as(expected)*.037)/max(1,expected.numel())
   rec.flat.grad=cot*(2*(rank+1)/(world*(world+1)))
   dx=runtime.backward(rec);reduce_gradients(params,'bucket');expected.backward(cot)
   prefix=f'r{ratio}-{strategy}-{i}-';compare(rec.flat,expected,prefix+'output',checks);compare(dx,rx.grad[lo:hi],prefix+'input-gradient',checks)
   for name,p,q in zip(names,params,rparams):compare(p.grad,q.grad,prefix+name+'-gradient',checks)
   if update:
    opt.step();ropt.step()
    for name,p,q in zip(names,params,rparams):compare(p,q,prefix+name+'-update',checks)
   details.append(dict(ratio=ratio,lengths=lengths,strategy=strategy,updated=update,valid_end_ids=logical_ends.tolist(),rotary_positions=(metadata(lengths,'cuda')[0][logical_ends]-(ratio-1)).tolist(),communication=rec.communication,source_supply_counts=getattr(rec,'transfer',None).recv_counts))
   del rec,expected,rx,dx
  del model,ref,opt,ropt
 passed=all(x['passed'] for x in checks)
 (out/f'check-rank{rank}.json').write_text(json.dumps(dict(status='PASS' if passed else 'FAIL',checks=checks,details=details),indent=2));statuses=[None]*world;dist.all_gather_object(statuses,passed);assert all(statuses)
 b=load_settings(['calibration_default8192'],8192)[0];lengths=b['lengths'];n=sum(lengths);block=(n+world-1)//world;lo=rank*block;hi=min(n,lo+block)
 torch.manual_seed(117);full=torch.randn(n,c['width'],device='cuda')*.1;timings=[]
 for ratio in [4,128]:
  cls=ReferenceLayer if ratio==4 else HCAReference;model=cls(c,lengths,'O',device='cuda').initialize(314);params=[model.p['attention__compress__'+s] for s in ['kv','gate','bias','norm']]
  runtime=csa if ratio==4 else hca;adapter=LayerCompressor(model,'attention__compress__',c['head_dim']) if ratio==4 else model
  for strategy in ['flat','grouped']:
   for policy in ['legacy','ordered']:
    samples=[]
    for j in range(6):
     model.zero_grad(set_to_none=True);dist.barrier();torch.cuda.synchronize();start=time.perf_counter()
     rec=runtime.forward(adapter,full[lo:hi],lengths,strategy,bank_policy=policy);rec.flat.grad=torch.ones_like(rec.flat)/world
     runtime.backward(rec);reduce_gradients(params,'bucket');torch.cuda.synchronize()
     ms=torch.tensor((time.perf_counter()-start)*1000,device='cuda');dist.all_reduce(ms,op=dist.ReduceOp.MAX)
     if j>=3:samples.append(float(ms))
     communication=rec.communication;del rec
    k=sum(x//ratio for x in lengths);counts=communication['bank']['counts'] if policy=='ordered' else None
    timings.append(dict(ratio=ratio,strategy=strategy,policy=policy,warmup=3,samples_ms=samples,median_ms=statistics.median(samples),communication=communication,
     old_bank_recipe=dict(forward_collectives=3,forward_count_ID_collectives=2,backward_collectives=1,backward_full_bank_SUM_elements=k*c['head_dim']) if policy=='legacy' else None,
     scope='same row-source ->replicated bank; complete projection/pool/bank F+B and compression-parameter SUM, no AdamW; ordered metadata/list conversions/local sum timed'))
  del model
 result=dict(status='PASS',checks=checks,details=details,timings=timings,configuration=c,inputs={k:v for k,v in b.items() if k!='tokens'},snapshot=os.environ['DSK_SNAPSHOT'],scope='optional CSA attention/HCA ordered-bank subgraph; automatic planning pending, legacy defaults/profile unchanged, Feature runtime unchanged')
 (out/f'rank{rank}.json').write_text(json.dumps(result,indent=2))
 if rank==0:print(out,statuses,flush=True)
 dist.destroy_process_group()
if __name__=='__main__':run()
