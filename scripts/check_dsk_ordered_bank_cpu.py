import os,json,datetime
from pathlib import Path
import torch
import torch.distributed as dist
from cfp.runtime.dsk_ordered_bank import forward,backward
dist.init_process_group('gloo',timeout=datetime.timedelta(seconds=20))
rank=dist.get_rank();world=dist.get_world_size();assert world==4
results=[]
for lengths,ratio in [([582,58],4),([475],128),([58],128)]:
 n=sum(lengths);start=0;ee=[]
 for length in lengths:
  ee += [start+(i+1)*ratio-1 for i in range(length//ratio)];start+=length
 ends=torch.tensor(ee,dtype=torch.long);k=len(ee);expected=torch.arange(k*3,dtype=torch.float32).reshape(k,3)
 for strategy in ['flat','grouped']:
  block=(n+world-1)//world if strategy=='grouped' else (k+world-1)//world
  owners=[min(world-1,(e if strategy=='grouped' else i)//block) for i,e in enumerate(ee)] if k else []
  rows=torch.tensor([i for i,v in enumerate(owners) if v==rank],dtype=torch.long)
  flat,record=forward(expected[rows],rows,ends,n,strategy)
  assert torch.equal(flat,expected)
  dx=backward(torch.full_like(flat,rank+1),record)
  assert torch.equal(dx,torch.full_like(expected[rows],world*(world+1)//2))
  results.append(dict(lengths=lengths,ratio=ratio,strategy=strategy,local_outputs=len(rows),status='PASS',communication=record.communication))
p=Path(os.environ['CPU_OUT']);p.mkdir(parents=True,exist_ok=True);(p/f'rank{rank}.json').write_text(json.dumps(results,indent=2))
dist.destroy_process_group()
