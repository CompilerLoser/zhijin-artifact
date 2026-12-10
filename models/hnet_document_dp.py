"""Direct PyTorch complete-document DP; no CFP activation fetch or block VJP."""
import torch
import torch.distributed as dist
from models.hnet_training import sum_gradient_bucket

def assign_documents(lengths,world,mode='contiguous',document_ids=None):
 if mode=='contiguous':return [min(world-1,i//((len(lengths)+world-1)//world)) for i in range(len(lengths))]
 if mode!='balanced':raise ValueError(mode)
 ids=document_ids or [str(i) for i in range(len(lengths))];loads=[0]*world;owners=[None]*len(lengths)
 for i in sorted(range(len(lengths)),key=lambda i:(-lengths[i],ids[i],i)):
  r=min(range(world),key=lambda r:(loads[r],r));owners[i]=r;loads[r]+=lengths[i]
 return owners

def forward(model,tokens,local_lengths,global_lengths):
 """Global objective decomposed into local differentiable contributions.
 f=global selected/N is discrete; p=sum local boundary probs/N is differentiable.
 SUM_r aux_r = [(1-f)+(ratio*f-1)*global_p]*ratio/(ratio-1).
 """
 world=dist.get_world_size();n=sum(global_lengths);valid=n-len(global_lengths)
 if local_lengths:
  r=model(tokens,local_lengths);core=r['core'];selected=core['boundary_mask'].sum().detach().float();prob=core['boundary_prob'][:,1].sum()
  ce=r['ce']*((sum(local_lengths)-len(local_lengths))/valid)
 else:
  anchor=model.head.weight[0,0]*0;selected=anchor.detach().clone();prob=anchor;ce=anchor;r=dict(logits=model.head.weight.new_empty((0,256)),core=dict(selected_counts=[]))
 dist.all_reduce(selected,op=dist.ReduceOp.SUM)
 f=selected/n;ratio=model.core.target_ratio
 aux=((1-f)/world+(ratio*f-1)*prob/n)*ratio/(ratio-1)
 r['global_contribution_loss']=ce+.01*aux
 r['dp_communication']=dict(selected_count_SUM_elements=1,activation_fetches=0,objective='global effective-target CE + coupled global selected ratio/probability aux',selected_counts=r['core']['selected_counts'])
 return r

def backward(model,result):
 result['global_contribution_loss'].backward()
 result['dp_communication']['parameter_bucket']=sum_gradient_bucket(model.parameters())
