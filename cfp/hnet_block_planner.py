"""Restricted whole-LM block-level MILP, not nested with the core planner."""
import json,sys,itertools
import numpy as np
from scipy.optimize import milp,Bounds,LinearConstraint
from cfp.hnet_block_analysis import derive_blocks
L=('document','replicated');N=('encoder','core','decoder')
def solve(req):
 proof=derive_blocks(req['identity'].get('configuration',{}).get('selected_row_core',False));choices=proof['block_candidates']
 profiles=req['profiles'];cost={k:sum(p['cost'][k] for p in profiles)/len(profiles) for k in profiles[0]['cost']}
 names=list(cost);ix={n:i for i,n in enumerate(names)};rows=[];lower=[];upper=[]
 def row(terms,lo,hi=None):
  a=np.zeros(len(names))
  for k,v in terms.items():a[ix[k]]=v
  rows.append(a);lower.append(lo);upper.append(lo if hi is None else hi)
 for n in N:
  row({f'x_{n}_{l}':1 for l in choices[n]},1)
  for l in choices[n]:
   if l not in proof['block_candidates'][n]:row({f'x_{n}_{l}':1},0)
 for edge,(src,dst) in enumerate(zip(N,N[1:])):
  for l in choices[src]:row({**{f'z_{edge}_{l}_{r}':1 for r in choices[dst]},f'x_{src}_{l}':-1},0)
  for r in choices[dst]:row({**{f'z_{edge}_{l}_{r}':1 for l in choices[src]},f'x_{dst}_{r}':-1},0)
 for l in L:
  row({f'y_entry_{l}':1,f'x_encoder_{l}':-1},0)
  row({f'y_exit_{l}':1,f'x_decoder_{l}':-1},0)
 # One shared document/reset/owner map used by every block.
 for n in N:
  for l in choices[n]:row({'y_shared_identity':1,f'x_{n}_{l}':-1},0,1)
 row({'y_common_training':1},1)
 # Conservative bound covers ALL implemented layouts, including both replica
 # boundaries; no balanced-document assumption. It is an LM, not core, bound.
 bound=req['memory']['estimated_bytes'];budget=req['domain']['budget_bytes']
 row({f'x_encoder_{l}':bound for l in L},0,budget)
 result=milp([cost[k] for k in names],integrality=np.ones(len(names)),bounds=Bounds(0,1),constraints=LinearConstraint(rows,lower,upper))
 assert result.x is not None,result.message
 selected={k for k,v in zip(names,result.x) if v>.5}
 plan={n:next(l for l in choices[n] if f'x_{n}_{l}' in selected) for n in N}
 oracle=[]
 for v in itertools.product(*(choices[n] for n in N)):
  keys=[f'x_{n}_{l}' for n,l in zip(N,v)]+[f'z_{i}_{v[i]}_{v[i+1]}' for i in range(2)]+[f'y_entry_{v[0]}',f'y_exit_{v[2]}','y_shared_identity','y_common_training']
  oracle.append(dict(plan=dict(zip(N,v)),estimated_ms=sum(cost[k] for k in keys)))
 assert abs(result.fun-min(x['estimated_ms'] for x in oracle))<1e-6
 return dict(selected=plan,estimated_ms=float(result.fun),variables=names,selected_variables=sorted(selected),coefficients=cost,oracle=oracle,
  identity=req['identity'],domain=req['domain'],memory=req['memory'],calibration=[p['sample'] for p in profiles],
  analysis=proof,
  scope='three-node whole-LM restricted block planner; enabled 8/12 assignments executable, CPU enumeration only post-solve oracle; old internal core planner remains separate',
  limitations='empirical calibration block means over small real samples, no extrapolation or ranking guarantee; no nested core strategy search')
if __name__=='__main__':open(sys.argv[2],'w').write(json.dumps(solve(json.load(open(sys.argv[1]))),indent=2))

