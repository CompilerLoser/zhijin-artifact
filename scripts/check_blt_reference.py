"""CPU semantic checks; all patch boundaries here are ARTIFICIAL fixtures."""
import ast,copy,hashlib,json
from pathlib import Path
import torch
from torch.nn import functional as F
from models.blt_reference import BLTCore,patch_ids,patch_mask,mean_pool,next_byte_loss
from workloads.blt.load import load_setting

torch.set_num_threads(1);torch.manual_seed(912)
root=Path('materials/blt/bytelatent');ns={'torch':torch}
def official(path,names):
 tree=ast.parse(path.read_text());nodes=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in names]
 exec(compile(ast.Module(body=nodes,type_ignores=[]),str(path),'exec'),ns)
official(root/'model/blt.py',{'patch_ids_from_lengths','decoder_patch_ids_from_lengths','create_patch_mask_from_ids','get_blt_input','fill_tokens'})
official(root/'model/utils.py',{'patch_reduce'})
# N=12, first=1 and total13 include the not-yet-input next-token slot.
p=torch.tensor([1,3,2,4,3]);n=12;enc=patch_ids(p,n);dec=patch_ids(p[1:],n)
torch.testing.assert_close(enc,ns['patch_ids_from_lengths'](p[None],n)[0])
torch.testing.assert_close(dec,ns['decoder_patch_ids_from_lengths'](p[None],0,n)[0])
assert dec.tolist()==[0,0,0,1,1,2,2,2,2,3,3,3]
# Decoder patch is completed no later than current byte t (target is t+1).
assert (p.cumsum(0)[dec]-1<=torch.arange(n)).all()
for window in [None,2]:
 for query_patch,ids in [(True,enc),(False,dec)]:
  ours=patch_mask(torch.arange(len(p)) if query_patch else ids,ids if query_patch else torch.arange(len(p)),window)
  ref=ns['create_patch_mask_from_ids'](ids[None],len(p),window=window,patches_as_queries=query_patch)[0]
  torch.testing.assert_close(ours,ref)
x=torch.randn(n,16,requires_grad=True);pooled=mean_pool(x,enc,len(p));ref=ns['patch_reduce'](x[None],len(p),'mean',enc[None])[0]
torch.testing.assert_close(pooled,ref)
w=torch.randn_like(pooled)
for u,v in zip(torch.autograd.grad((pooled*w).sum(),(x,),retain_graph=True),torch.autograd.grad((ref*w).sum(),(x,))):torch.testing.assert_close(u,v)
# Actual loader bytes, short prefixes ONLY for unit fixtures, not complete-doc workloads.
b=load_setting('workloads/blt/settings.json','calibration_4096')
docs=[torch.tensor(b['tokens'][a:a+k],dtype=torch.long) for a,k in zip(b['offsets'][:-1],[12,9])]
tokens=torch.cat(docs);lengths=[12,9];patches=[p.tolist(),[1,2,3,4]]
e,_,d=ns['get_blt_input'](docs[0][None],False,0,4,0)
assert torch.equal(e,docs[0][None]) and torch.equal(d,e)  # no synthetic BOE in dynamic mode
model=BLTCore(encoder_window=2,decoder_window=2)
r=model(tokens,lengths,patches)
# Packed API vs independent documents, including embedding parameter gradients.
single=torch.cat([model(t,[len(t)],[pl])['logits'] for t,pl in zip(docs,patches)])
torch.testing.assert_close(r['logits'],single)
w=torch.randn_like(single)
gp=torch.autograd.grad((r['logits']*w).sum(),model.embedding.weight,retain_graph=True)[0]
gi=torch.autograd.grad((single*w).sum(),model.embedding.weight)[0];torch.testing.assert_close(gp,gi)
# Change future byte inside a patch: logits strictly before it cannot change.
for future in [1,3,5,8,11]:
 t=tokens.clone();t[future]=4+(int(t[future])+17)%256
 y=model(t,lengths,patches)['logits']
 torch.testing.assert_close(r['logits'][:future],y[:future],atol=3e-6,rtol=2e-5)
 torch.testing.assert_close(r['logits'][12:],y[12:],atol=3e-6,rtol=2e-5)
# A future patch repartition preserves the prefix's mapping/logits.
changed=[[1,3,2,2,2,3],patches[1]]
y=model(tokens,lengths,changed)['logits'];torch.testing.assert_close(r['logits'][:5],y[:5],atol=3e-6,rtol=2e-5)
# Alter only future latent rows: no earlier decoder cross output can see them.
meta=r['documents'][0];h=model.encoder(model.embedding(docs[0]),model.local_window)
z=meta['latent'];z2=z.detach().clone();z2[2:]+=7
u=model.decoder_cross(h,z,meta['decoder_cross_mask']);v=model.decoder_cross(h,z2,meta['decoder_cross_mask'])
torch.testing.assert_close(u[:5],v[:5],atol=3e-6,rtol=2e-5)
# Boundary change -> finite full gradient for same core.
losses=[]
for pl in (patches,changed):
 model.zero_grad(set_to_none=True);out=model(tokens,lengths,pl)['logits'];loss=next_byte_loss(out,tokens,lengths);loss.backward()
 assert torch.isfinite(out).all() and all(t.grad is not None and torch.isfinite(t.grad).all() for t in model.parameters())
 losses.append(float(loss.detach()))
# Exercise empty final next-token-only slot (official pool returns zeros).
model(docs[0],[12],[[1,3,2,6,1]])
# Real complete docs, but deliberately ARTIFICIAL fixed patch fixture; no entropy claim.
def fixture(n):
 result=[1];remaining=n
 while remaining:take=min(32,remaining);result.append(take);remaining-=take
 return result
full=torch.tensor(b['tokens'].astype('int64'));pl=[fixture(int(n)) for n in b['lengths']]
model.zero_grad(set_to_none=True);out=model(full,b['lengths'],pl)['logits'];loss=next_byte_loss(out,full,b['lengths']);loss.backward()
assert torch.isfinite(out).all() and all(t.grad is not None and torch.isfinite(t.grad).all() for t in model.parameters())
result=dict(status='passed',source_commit='bbc205c2b7feae2b66c3c76912432002285db559',device='cpu',torch=torch.__version__,scope='tiny connected BLT mathematical core; artificial patches only; no entropy weights or performance result',checks=['official encoder/decoder patch IDs','official cross masks None/window2 both directions','official mean pool forward/gradient','dynamic no-BOE first-patch/next-token semantics','packed versus separate output/embedding gradients','future-byte, future-patch and changed-future-boundary causality','changed boundaries finite all parameter gradients','empty final next-token patch','complete real documents with artificial patch fixture finite gradients'],unit_losses=losses,complete_docs=dict(ids=b['document_ids'],token_lengths=b['lengths'].tolist(),patch_counts=[len(p) for p in pl],fixture='first1 then chunks<=32 including next-token slot; NOT entropy',loss=float(loss.detach())),code_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path('models/blt_reference.py'),Path(__file__)]})
path=Path('runs/blt-reference-cpu/result.json');path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
