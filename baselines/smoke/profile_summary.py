import json
from pathlib import Path
def save_profile(prof,path):
    rows=[dict(name=e.key,count=e.count,self_cpu_ms=e.self_cpu_time_total/1000,
               cpu_total_ms=e.cpu_time_total/1000,self_device_ms=e.self_device_time_total/1000,
               device_total_ms=e.device_time_total/1000,shapes=e.input_shapes)
          for e in prof.key_averages(group_by_input_shape=True)]
    out=dict(top_self_cpu=sorted(rows,key=lambda e:e['self_cpu_ms'],reverse=True)[:20],
             top_self_device=sorted(rows,key=lambda e:e['self_device_ms'],reverse=True)[:20],
             phases=[e for e in rows if e['name'].startswith('step/')],
             communication=[e for e in rows if any(k in e['name'].lower() for k in ('nccl:','c10d::send','c10d::recv','all_gather','reduce_scatter'))],
             note='CPU/CUDA totals may overlap; never sum as wall time. No raw trace exported.')
    Path(path).write_text(json.dumps(out,indent=2))
