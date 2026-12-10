import datetime,json,os
from pathlib import Path
import torch
import torch.distributed as dist
from models.dsk_compress import metadata
from cfp.costing import access
from cfp.runtime.transport import owner,fetch,fetch_backward
rank=int(os.environ['RANK']);world=int(os.environ['WORLD_SIZE']);local=int(os.environ['LOCAL_RANK'])
torch.cuda.set_device(local);dist.init_process_group('nccl',timeout=datetime.timedelta(seconds=90),device_id=torch.device('cuda',local))
assert world==4
rows=[]
for lengths in [[5,27],[6,26]]:
    pos,ends,ids,mask=metadata(lengths,'cuda');mine=owner(ends,32,world)==rank
    unique=torch.unique(ids[mine][mask[mine]],sorted=True)
    source=torch.arange(rank*8,(rank+1)*8,device='cuda').float()[:,None]
    values,r=fetch(source,unique,32)
    assert torch.equal(values[:,0],unique.float())
    dx=fetch_backward(torch.ones_like(values),r)
    expected=torch.zeros(32,device='cuda');expected[unique]=1;dist.all_reduce(expected)
    assert torch.equal(dx[:,0],expected[rank*8:(rank+1)*8])
    predicted=access(lengths,4,'grouped')
    assert sum(r.send_counts)==predicted['source_recv'][rank]
    assert sum(r.recv_counts)==predicted['source_send'][rank]
    rows.append(dict(lengths=lengths,population=predicted['population'],source_recv=predicted['source_recv'],source_send=predicted['source_send']))
assert rows[0]['population']==rows[1]['population'] and rows[0]['source_recv']!=rows[1]['source_recv']
if rank==0:
    out=Path(__file__).resolve().parents[1]/'runs'/('access-'+os.environ['SLURM_JOB_ID']);out.mkdir(exist_ok=True)
    (out/'result.json').write_text(json.dumps(dict(status='PASS',job=os.environ['SLURM_JOB_ID'],cases=rows),indent=2));print('SAME_SHAPE_DIFFERENT_ACCESSES_PASS',flush=True)
dist.destroy_process_group()
