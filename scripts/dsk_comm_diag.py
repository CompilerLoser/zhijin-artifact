import os,json,socket,datetime
from pathlib import Path
import torch
import torch.distributed as d
rank=int(os.environ['RANK']);local=int(os.environ['LOCAL_RANK']);world=int(os.environ['WORLD_SIZE'])
torch.cuda.set_device(local)
out=Path(os.environ['DIAG_OUT']);out.mkdir(parents=True,exist_ok=True)
info=dict(rank=rank,host=socket.gethostname(),local_rank=local,gpu=torch.cuda.get_device_name(local),mode=os.environ['DIAG_MODE'],ib_disable=os.environ.get('NCCL_IB_DISABLE'),visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'))
(out/f'rank{rank}-start.json').write_text(json.dumps(info,indent=2))
d.init_process_group('nccl',timeout=datetime.timedelta(seconds=50))
counts=torch.tensor([(rank+j)%3 for j in range(world)],device='cuda',dtype=torch.int64)
received=torch.empty_like(counts);d.all_to_all_single(received,counts)
expected=torch.tensor([(j+rank)%3 for j in range(world)],device='cuda')
assert torch.equal(received,expected)
send=counts.tolist();recv=received.tolist()
values=torch.tensor([rank*1000+j*10+k for j in range(world) for k in range(send[j])],device='cuda',dtype=torch.float32)
got=torch.empty(sum(recv),device='cuda');d.all_to_all_single(got,values,recv,send)
expected_values=torch.tensor([j*1000+rank*10+k for j in range(world) for k in range(recv[j])],device='cuda',dtype=torch.float32)
assert torch.equal(got,expected_values)
inverse=torch.empty_like(values);d.all_to_all_single(inverse,got,send,recv);assert torch.equal(inverse,values)
stat=torch.tensor(float((rank+1)**2),device='cuda');d.all_reduce(stat);assert float(stat)==sum((j+1)**2 for j in range(world))
rms=(stat/world).sqrt();assert abs(float(rms)-(sum((j+1)**2 for j in range(world))/world)**.5)<1e-6
d.barrier();torch.cuda.synchronize()
info.update(status='PASS',counts=send,received_counts=recv,payload_elements=values.numel(),sum_squares=float(stat),rms=float(rms),paired_inverse_exact=True)
(out/f'rank{rank}.json').write_text(json.dumps(info,indent=2))
d.destroy_process_group()
