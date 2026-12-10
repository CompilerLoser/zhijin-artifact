"""Three actual LM blocks: independent document or replicated strategy."""
import torch
import torch.distributed as dist
from torch.nn import functional as F
from cfp.runtime.transport import fetch,fetch_indexed,indexed_backward,owner
from models.hnet_distributed import stats
from models.hnet_training import sum_gradient_bucket
LAYOUTS=('document','replicated')
class BlockContext:
 def __init__(self,lengths,device,owner_policy="contiguous",document_ids=None):
  self.lengths=list(lengths);self.n=sum(lengths);self.rank=dist.get_rank();self.world=dist.get_world_size()
  self.ids=torch.arange(self.n,device=device)
  docs=torch.repeat_interleave(torch.arange(len(lengths),device=device),torch.tensor(lengths,device=device))
  from models.hnet_document_dp import assign_documents
  self.owner_policy=owner_policy;self.doc_owners=assign_documents(lengths,self.world,owner_policy,document_ids)
  self.owners=torch.tensor(self.doc_owners,device=device,dtype=torch.long)[docs];self.doc_ids=self.ids[self.owners==self.rank]
  self.own_docs=[i for i,r in enumerate(self.doc_owners) if r==self.rank]
  self.doc_lengths=[lengths[i] for i in self.own_docs];block=(self.n+self.world-1)//self.world
  self.rows=self.ids[self.rank*block:min(self.n,(self.rank+1)*block)]
 def ids_for(self,layout):return self.ids if layout=='replicated' else self.doc_ids
 def lengths_for(self,layout):return self.lengths if layout=='replicated' else self.doc_lengths
 def convert(self,source,src,dst):
  if src==dst:return source.detach().requires_grad_(True),('identity',),dict(protocol='reuse local storage',payload_rows=0)
  if src=='replicated':
   ids=self.rows if dst=='row' else self.ids_for(dst)
   return source[ids].detach().requires_grad_(True),('select',ids,len(source)),dict(protocol='local replica select',payload_rows=0)
  ids=self.rows if dst=='row' else self.ids_for(dst)
  value,r=fetch_indexed(source.detach(),self.doc_ids,ids,self.owners)
  return value,('indexed',r),dict(protocol='indexed counts/IDs/values + indexed SUM adjoint',**stats(r))
 @staticmethod
 def reverse(gradient,record):
  if record[0]=='identity':return gradient
  if record[0]=='indexed':return indexed_backward(gradient,record[1])
  out=gradient.new_zeros((record[2],gradient.shape[1]));out.index_add_(0,record[1],gradient);return out

def core_block(core,x,ctx,layout):
 lengths=ctx.lengths_for(layout)
 if lengths:
  a=core(x,lengths);y=a['output'];selected=a['boundary_mask'].sum().detach().float();prob=a['boundary_prob'][:,1].sum();counts=a['selected_counts']
 else:y=x*1;selected=x.new_zeros(());prob=x.sum()*0;counts=[]
 if layout=='document':dist.all_reduce(selected)
 f=selected/ctx.n;ratio=core.target_ratio
 prob=prob/(ctx.world if layout=='replicated' else 1)
 aux=((1-f)/ctx.world+(ratio*f-1)*prob/ctx.n)*ratio/(ratio-1)
 return y,aux,counts

def execute_blocks(model,local_tokens,lengths,plan,invocation=0,owner_policy="contiguous",document_ids=None):
 e,c,d=[plan[k] for k in ('encoder','core','decoder')]
 assert e in LAYOUTS and d in LAYOUTS and c in (*LAYOUTS,'selected_row')
 core_layout='document' if c=='selected_row' else c
 ctx=BlockContext(lengths,local_tokens.device,owner_policy,document_ids)
 raw,tr=fetch(local_tokens[:,None].float(),ctx.ids_for(e),ctx.n)
 el=ctx.lengths_for(e)
 encoded=model.encoder(model.embedding(raw[:,0].long()),el) if el else raw.new_empty((0,model.embedding.embedding_dim),requires_grad=True)
 encoded.retain_grad();cx,ec,ecs=ctx.convert(encoded,e,core_layout)
 extra=None;internal=None
 if c=='selected_row':
  from models.hnet_core_row import forward
  cy,aux,counts,extra,internal=forward(model.core,cx,ctx)
 else:cy,aux,counts=core_block(model.core,cx,ctx,c)
 dx,cd,cds=ctx.convert(cy,core_layout,d);dl=ctx.lengths_for(d)
 decoded=model.decoder(dx,dl) if dl else dx*1
 hx,dh,dhs=ctx.convert(decoded,d,'row');logits=model.head(hx)
 next_ids=(ctx.rows+1).clamp(max=ctx.n-1)
 if e=='replicated':
  target=raw[next_ids,0].long();target_stats=dict(protocol='reuse shared entry byte replica',payload_rows=0)
 else:
  target,tt=fetch(local_tokens[:,None].float(),next_ids,ctx.n);target=target[:,0].long();target_stats=stats(tt)
 ends=torch.tensor(lengths,device=local_tokens.device).cumsum(0)-1
 valid=~(ctx.rows[:,None]==ends[None]).any(1)
 ce=F.cross_entropy(logits[valid],target[valid],reduction='sum')/(ctx.n-len(lengths))
 model.block_record=(ctx,encoded,cx,cy,aux,dx,decoded,hx,ec,cd,dh,ce,extra)
 model.communication=dict(owner_policy=owner_policy,doc_owners=ctx.doc_owners,core_internal=internal,invocation=invocation,plan=plan,own_docs=ctx.own_docs,selected_counts=counts,
  entry=stats(tr),encoder_core=ecs,core_decoder=cds,exit=dhs,target=target_stats,
  core_aux='one scalar count SUM for document; replica contribution divided by world',
  shared='identity/owner/reset metadata reused across blocks; replicated entry bytes reused by targets')
 return dict(logits=logits,loss=ce+.01*aux,encoded=encoded,encoded_ids=ctx.ids_for(e))

def backward_blocks(model):
 ctx,encoded,cx,cy,aux,dx,decoded,hx,ec,cd,dh,ce,extra=model.block_record
 ce.backward();decoded.backward(ctx.reverse(hx.grad,dh))
 if extra is None:torch.autograd.backward((cy,aux),(ctx.reverse(dx.grad,cd),aux.new_tensor(.01)))
 else:
  from models.hnet_core_row import paired_backward
  paired_backward(extra,ctx.reverse(dx.grad,cd),aux.new_tensor(.01))
 encoded.backward(ctx.reverse(cx.grad,ec))
 model.communication['parameter_bucket']=sum_gradient_bucket(model.parameters())
 model.block_record=None

