"""Independent projected-backend profile; row query fixed, two three-way nodes."""
import json,sys,itertools
import numpy as np
from scipy.optimize import milp,Bounds,LinearConstraint
from cfp.dsk_projected_analysis import analyze
from cfp.configuration import identity
RECIPE='dsk-csa4-rowowner-projection-feature-bank-v1'
def solve(req,flat_only=False):
 assert req['identity']==dict(**identity(req['configuration'],req['world']),recipe=RECIPE,kernel='FP32 eager full-layer YaRN')
 proof=analyze(req['source'],req['configuration'],req['world'])
 allowed={k:[s for s in v if not(flat_only and s=='grouped')] for k,v in proof['candidates'].items()}
 costs={'x_query_row':0.,'y_shared_metadata':req['metadata_ms'],'y_parameter_update':req['parameter_update_ms']}
 for chain in ('attention','indexer'):
  for s in allowed[chain]:
   p=req['profiles'][chain][s]
   # Whole recipe includes one common row-owner projection. KV bank has
   # multiple consumers but is materialized once via y, never per consumer.
   costs[f'x_{chain}_{s}']=max(0.,p['total_ms']-p['bank_ms'])
   costs[f'z_{chain}_row_{s}']=0.
   costs[f'y_{chain}_{s}_bank']=p['bank_ms']
 names=list(costs);ix={n:i for i,n in enumerate(names)};rows=[];lo=[];hi=[]
 def eq(terms,v):
  a=np.zeros(len(names))
  for k,c in terms.items():a[ix[k]]=c
  rows.append(a);lo.append(v);hi.append(v)
 eq({'x_query_row':1},1)
 for chain,strategies in allowed.items():
  eq({f'x_{chain}_{s}':1 for s in strategies},1)
  for s in strategies:
   eq({f'z_{chain}_row_{s}':1,f'x_{chain}_{s}':-1},0)
   eq({f'y_{chain}_{s}_bank':1,f'z_{chain}_row_{s}':-1},0)
 eq({'y_shared_metadata':1,'x_query_row':-1},0);eq({'y_parameter_update':1,'x_query_row':-1},0)
 assert req['memory_bound_bytes']<=req['budget_bytes']
 result=milp([costs[k] for k in names],integrality=np.ones(len(names)),bounds=Bounds(0,1),constraints=LinearConstraint(rows,lo,hi));assert result.x is not None
 chosen={k for k,v in zip(names,result.x) if v>.5}
 pick={c:next(s for s in allowed[c] if f'x_{c}_{s}' in chosen) for c in allowed}
 oracle=[]
 for a,b in itertools.product(allowed['attention'],allowed['indexer']):
  keys=['x_query_row','y_shared_metadata','y_parameter_update']
  for c,s in [('attention',a),('indexer',b)]:keys += [f'x_{c}_{s}',f'z_{c}_row_{s}',f'y_{c}_{s}_bank']
  oracle.append(dict(attention=a,indexer=b,ms=sum(costs[k] for k in keys)))
 assert abs(result.fun-min(o['ms'] for o in oracle))<1e-6
 return dict(selected=dict(query='row',attention_compression=pick['attention'],indexer_compression=pick['indexer'],world=req['world']),
  backend='projected',ratio=4,parameter_elements=req.get('parameter_elements'),parameter_shapes=req.get('parameter_shapes'),identity=req['identity'],flat_only=flat_only,allowed=allowed,analysis=proof,variables=names,selected_variables=sorted(chosen),costs=costs,
  estimated_selected_scope_ms=float(result.fun),oracle=oracle,memory_bound_bytes=req['memory_bound_bytes'],
  scope='row-query projected compression choices; both chains choose jointly with fixed local query factors and shared banks/metadata. Noncompression decoder compute is candidate-invariant and excluded from cost; not whole-layer latency prediction.',
  limitations='short empirical real-length calibration; bank cost subtracted from total and clamped nonnegative when noisy; no ranking guarantee. Old source backend profile incompatible.')
if __name__=='__main__':
 r=json.load(open(sys.argv[1]));open(sys.argv[2],'w').write(json.dumps(dict(full=solve(r),flat_only=solve(r,True)),indent=2))

