"""Check-only state alignment, never part of the PP execution/benchmark."""
import torch
import torch.distributed as dist

def align_reference(model,opt,ref,ropt,width):
 rank=dist.get_rank();owned=dict(model.named_parameters())
 for stage in (0,1):
  selected=[(name,q) for name,q in ref.named_parameters() if (0 if name.startswith('embedding.') or name.startswith('layers.0.') else 1)==stage]
  count=sum(q.numel() for _,q in selected);source=stage*width
  if rank==source:
   params=[owned[name.replace(f'layers.{stage}.','layers.0.')] for name,_ in selected]
   packed=torch.cat([v.detach().reshape(-1) for key in ('parameter','exp_avg','exp_avg_sq') for p in params for v in [p if key=='parameter' else opt.state[p][key]]])
   step_values=[float(opt.state[p]['step']) for p in params];assert min(step_values)==max(step_values)
   step=torch.tensor(step_values[0],device='cuda')
  else:packed=torch.empty(3*count,device='cuda');step=torch.empty((),device='cuda')
  dist.broadcast(packed,src=source);dist.broadcast(step,src=source)
  offset=0
  with torch.no_grad():
   for key in ('parameter','exp_avg','exp_avg_sq'):
    for _,q in selected:
     target=q if key=='parameter' else ropt.state[q][key]
     target.copy_(packed[offset:offset+q.numel()].view_as(q));offset+=q.numel()
   for _,q in selected:ropt.state[q]['step'].fill_(float(step))
  del packed
 return 'All serial parameters and Adam first/second moments/step copied from actual corresponding PP stage before diagnostic invocation; check-only world broadcasts.'

