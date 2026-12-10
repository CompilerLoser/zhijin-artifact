"""2/4 GPU BLT cross subgraphs, artificial boundaries; NO performance claim."""
import copy,hashlib,json,os
from pathlib import Path
import torch
import torch.distributed as dist
from models.blt_distributed import BLTCross,metadata
from cfp.runtime.blt import Plan,forward,backward,row_ids

dist.init_process_group('nccl');rank=dist.get_rank();world=dist.get_world_size()
torch.cuda.set_device(int(os.environ['LOCAL_RANK']));device='cuda';torch.set_num_threads(1)
# Small case P2 for N12 leaves flat ranks2/3 with no encoder queries but source rows.
cases=[([12],[[1,12]]),([9,7],[[1,3,3,3],[1,2,3,2]])]
reports=[]
for side in ['encoder','decoder']:
 for window in [None,2]:
  for org in ['flat','grouped','flat_replicated']:
   torch.manual_seed(340);model=BLTCross(side).to(device);ref=copy.deepcopy(model)
   opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.01,eps=1e-5)
   ropt=torch.optim.AdamW(ref.parameters(),lr=.001,weight_decay=.01,eps=1e-5)
   plan=Plan(org,side,window)  # SAME plan/model/optimizer reused across changing membership.
   for case,(lengths,patches) in enumerate(cases):
    torch.manual_seed(800+case);meta=metadata(lengths,patches,side,window,device)
    source=torch.randn(meta['sources'],16,device=device,requires_grad=True)
    query=torch.randn(meta['queries'],16,device=device,requires_grad=True) if side=='decoder' else None
    sids=row_ids(meta['sources'],device);qids=row_ids(meta['queries'],device)
    local_source=source.detach()[sids];local_query=None if query is None else query.detach()[qids]
    opt.zero_grad(set_to_none=True);ropt.zero_grad(set_to_none=True)
    serial=ref(source,query,meta);record=forward(plan,model,local_source,local_query,meta)
    cot=torch.sin(torch.arange(serial.numel(),device=device).reshape_as(serial)*.19)/serial.numel()
    (serial*cot).sum().backward();dx,dq=backward(record,model,cot[qids])
    errors={'output':float((record['flat'].detach()-serial.detach()[qids]).abs().max()) if len(qids) else 0.,
            'source_grad':float((dx-source.grad[sids]).abs().max()) if len(sids) else 0.,
            'query_grad':0. if query is None or not len(qids) else float((dq-query.grad[qids]).abs().max()),
            'param_grad':max(float((p.grad-r.grad).abs().max()) for p,r in zip(model.parameters(),ref.parameters()))}
    for v in errors.values():assert v<3e-5,(side,window,org,case,errors)
    opt.step();ropt.step()
    errors['adamw']=max(float((p.detach()-r.detach()).abs().max()) for p,r in zip(model.parameters(),ref.parameters()))
    assert errors['adamw']<3e-5,(side,window,org,case,errors)
    entries=[None]*world;dist.all_gather_object(entries,dict(rank=rank,stats=record['stats'],errors=errors))
    if rank==0:reports.append(dict(side=side,window=window,organization=org,case=case,lengths=lengths,patches=patches,ranks=entries))
if rank==0:
 out=Path(f'runs/blt-distributed-{world}gpu-{os.environ.get("SLURM_JOB_ID","manual")}');out.mkdir(parents=True,exist_ok=True)
 result=dict(status='passed',world=world,adamw=dict(lr=.001,eps=1e-5,weight_decay=.01),scope='encoder pool/projection/cross and decoder regroup/cross subgraphs only; artificial patches; FP32; no entropy/performance claim',cases=reports,source_hashes={p:hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in ['models/blt_distributed.py','cfp/runtime/blt.py','scripts/check_blt_distributed.py']})
 (out/'result.json').write_text(json.dumps(result,indent=2)+'\n');print(str(out),flush=True)
dist.destroy_process_group()
