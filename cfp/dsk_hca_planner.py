"""Restricted HCA128 row-query plan: one true compression node, no Indexer."""
import json,sys
import numpy as np
from scipy.optimize import milp,Bounds,LinearConstraint
from cfp.configuration import identity
from cfp.dsk_projected_analysis import feature_legal
RECIPE='dsk-hca128-rowowner-projection-feature-bank-v1'
def solve(req,flat_only=False):
 expected=dict(**identity(req['configuration'],req['world']),recipe=RECIPE,ratio=128,indexer=False,kernel='FP32 eager full-layer YaRN')
 if 'max_tokens' in req['identity']:expected['max_tokens']=req['identity']['max_tokens']
 assert req['identity']==expected
 allowed=['flat']+([] if flat_only else ['grouped'])+(['feature'] if feature_legal(req['configuration'],req['configuration']['head_dim'],req['world']) else [])
 names=['x_query_row','y_metadata','y_parameters']
 costs=[0.,req['metadata_ms'],req['parameter_update_ms']]
 for s in allowed:
  v=req['profiles'][s];names += ['x_'+s,'z_row_'+s,'y_bank_'+s];costs += [v['exclusive_ms'] if 'exclusive_ms' in v else max(0,v['total_ms']-v['bank_ms']),0.,v['bank_ms']]
 ix={n:i for i,n in enumerate(names)};rows=[];rhs=[]
 def eq(items,v):
  r=np.zeros(len(names))
  for k,a in items.items():r[ix[k]]=a
  rows.append(r);rhs.append(v)
 eq({'x_query_row':1},1);eq({'y_metadata':1},1);eq({'y_parameters':1},1)
 eq({'x_'+s:1 for s in allowed},1)
 for s in allowed: eq({'z_row_'+s:1,'x_'+s:-1},0);eq({'y_bank_'+s:1,'z_row_'+s:-1},0)
 assert req['memory_bound_bytes']<=req['budget_bytes']
 res=milp(costs,integrality=np.ones(len(names)),bounds=Bounds(0,1),constraints=LinearConstraint(rows,rhs,rhs));assert res.x is not None
 picked=next(s for s in allowed if res.x[ix['x_'+s]]>.5)
 return dict(selected=dict(query='row',attention_compression=picked,indexer_compression='none',world=req['world']),
  identity=req['identity'],ratio=128,indexer=False,allowed=allowed,variables=names,estimated_scope_ms=float(res.fun),flat_only=flat_only,
  parameter_shapes=req['parameter_shapes'],parameter_elements=req['parameter_elements'],
  semantics='trusted HCA128 adapter: current complete block only, offsets[-127,0], per-document reset, shared pointwise projection, all causal visible blocks; no top-k/KL',
  scope='independent one-layer row-query compression choice; no cross-layer or pipeline search; excludes invariant noncompression decoder compute')
if __name__=='__main__':
 req=json.load(open(sys.argv[1]));open(sys.argv[2],'w').write(json.dumps(dict(full=solve(req),flat_only=solve(req,True)),indent=2))

