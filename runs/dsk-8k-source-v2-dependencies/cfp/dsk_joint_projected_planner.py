"""Small x/z/y CSA joint solver;18 assignments only as CPU posterior oracle."""
import itertools,json,sys
import numpy as np
from scipy.optimize import milp,Bounds,LinearConstraint
from cfp.dsk_projected_analysis import analyze
RECIPE='dsk-csa4-joint-exclusive-phases-v1'
def solve(req,flat_only=False):
 assert req['identity']['recipe']==RECIPE
 queries=['row','replicated'];proof=analyze(req['source'],req['configuration'],req['world'])
 proof=dict(proof,query_domain=['row','replicated'],
  projection='trusted CSA adapter: row source uses row-owner projection; replicated normalized source uses local needed-row projection or local Feature columns',
  shared_entry='one actual raw input/token fetch and paired inverse shared by query and both compression chains; external row->row',
  replicated_semantics='full query/window/mHC/MoE executed, only local output rows seed loss; compression-owner VJP and parameter/input adjoints SUM once, Indexer source detached')
 allowed={c:[s for s in v if not(flat_only and s=='grouped')] for c,v in proof['candidates'].items()}
 costs={}
 for q in queries:
  costs['x_query_'+q]=req['query'][q]['noncompression']
  costs['y_bucket_'+q]=req['query'][q]['bucket'];costs['y_update_'+q]=req['query'][q]['update']
 costs['y_shared_entry']=req['query']['replicated']['entry'];assert req['query']['row']['entry']==0
 for c,ss in allowed.items():
  for s in ss:
   costs[f'x_{c}_{s}']=0.
   for q in queries:
    costs[f'z_{q}_{c}_{s}']=req['factors'][q][c][s]['compression']
    costs[f'y_bank_{q}_{c}_{s}']=req['factors'][q][c][s]['bank']
 names=list(costs);ix={x:i for i,x in enumerate(names)};rows=[];low=[];high=[]
 def constraint(terms,lo,hi):
  a=np.zeros(len(names))
  for n,v in terms.items():a[ix[n]]=v
  rows.append(a);low.append(lo);high.append(hi)
 def eq(t,v):constraint(t,v,v)
 eq({f'x_query_{q}':1 for q in queries},1)
 for q in queries:
  eq({f'y_bucket_{q}':1,f'x_query_{q}':-1},0);eq({f'y_update_{q}':1,f'x_query_{q}':-1},0)
 eq({'y_shared_entry':1,'x_query_replicated':-1},0)
 for c,ss in allowed.items():
  eq({f'x_{c}_{s}':1 for s in ss},1)
  for q in queries:eq(dict([(f'z_{q}_{c}_{s}',1) for s in ss]+[(f'x_query_{q}',-1)]),0)
  for s in ss:
   eq(dict([(f'z_{q}_{c}_{s}',1) for q in queries]+[(f'x_{c}_{s}',-1)]),0)
   for q in queries:eq({f'y_bank_{q}_{c}_{s}':1,f'z_{q}_{c}_{s}':-1},0)
 constraint({f'x_query_{q}':req['memory_bound_bytes'][q] for q in queries},-np.inf,req['budget_bytes'])
 result=milp([costs[n] for n in names],integrality=np.ones(len(names)),bounds=Bounds(0,1),constraints=LinearConstraint(rows,low,high),options={'time_limit':10})
 assert result.success,result.message
 chosen={n for n,v in zip(names,result.x) if v>.5}
 q=next(q for q in queries if f'x_query_{q}' in chosen);pick={c:next(s for s in ss if f'x_{c}_{s}' in chosen) for c,ss in allowed.items()}
 oracle=[]
 for query,a,b in itertools.product(queries,allowed['attention'],allowed['indexer']):
  if req['memory_bound_bytes'][query]>req['budget_bytes']:continue
  keys=[f'x_query_{query}',f'y_bucket_{query}',f'y_update_{query}']+(['y_shared_entry'] if query=='replicated' else [])
  for chain,s in [('attention',a),('indexer',b)]:keys += [f'z_{query}_{chain}_{s}',f'y_bank_{query}_{chain}_{s}']
  oracle.append(dict(query=query,attention=a,indexer=b,ms=sum(costs[k] for k in keys)))
 assert abs(result.fun-min(x['ms'] for x in oracle))<1e-6
 return dict(selected=dict(query=q,attention_compression=pick['attention'],indexer_compression=pick['indexer'],world=req['world']),identity=req['identity'],allowed=allowed,analysis=proof,costs=costs,variables=names,selected_variables=sorted(chosen),predicted_profiled_step_ms=float(result.fun),oracle=oracle,flat_only=flat_only,memory_bound_bytes=req['memory_bound_bytes'],
 scope='single CSA4 row-boundary complete layer; query unary + conditional compression/bank +shared entry +bucket/AdamW. Synchronized profiling approximation, not uninstrumented walltime prediction.')
if __name__=='__main__':
 r=json.load(open(sys.argv[1]));open(sys.argv[2],'w').write(json.dumps(dict(full=solve(r),flat_only=solve(r,True)),indent=2))
