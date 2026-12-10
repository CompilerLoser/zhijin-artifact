"""Row-only LM legal subdomain of the existing core factor costs; CPU CLI."""
import json,sys,itertools
import numpy as np
from scipy.optimize import milp,Bounds,LinearConstraint
from cfp.layer_factors import factors,activation
from cfp.layer_planner import memory
from cfp.analysis import derive

def solve_row(req):
    costs,samples=factors(req);proof=derive(req['source'])
    peak=memory(req,'row');assert peak<=req['domain']['budget_bytes']
    # query=row is an explicit wrapper legality constraint. With that node
    # fixed, each local q/compression factor and shared KV conversion is tied
    # to its corresponding compression x; eliminate these equalities exactly.
    names=[(chain,g) for chain in ['attention','indexer'] for g in ['flat','grouped']]
    coefficients=[sum(costs[k] for k in [f'x_{chain}_{g}',f'z_{chain}_row_{g}',f'y_{chain}_{g}_kv']) for chain,g in names]
    constraints=LinearConstraint([[1,1,0,0],[0,0,1,1]],[1,1],[1,1])
    solved=milp(np.array(coefficients),integrality=np.ones(4),bounds=Bounds(0,1),constraints=constraints,options={'time_limit':5.})
    assert solved.x is not None,solved.message
    picked={chain:g for (chain,g),v in zip(names,solved.x) if v>.5}
    constant=costs['x_query_row']+costs['y_window']
    selected=dict(query='row',attention_compression=picked['attention'],indexer_compression=picked['indexer'],world=req['world'])
    selected_vars=activation('row',picked['attention'],picked['indexer'])
    oracle=[dict(attention=a,indexer=i,ms=sum(costs[k] for k in activation('row',a,i))) for a,i in itertools.product(['flat','grouped'],repeat=2)]
    assert abs(solved.fun+constant-min(v['ms'] for v in oracle))<1e-6
    return dict(selected=selected,selected_variables=sorted(selected_vars),estimated_core_ms=solved.fun+constant,
                core_peak_bound_bytes=peak,profile_identity=req['profile']['identity'],relation=proof,coefficients=costs,
                row_oracle=oracle,solver_status=int(solved.status),query_legal_domain=['row'],
                method='Existing layer_factors coefficients, query fixed row by wrapper legality; eliminate tied z/y, two binary node choices. Four row assignments only a posteriori oracle.',
                scope='Same structural core Plan reused per layer. Not full-LM/cross-layer global optimization; eager common/local profile terms are fixed candidate-invariant offsets, not compiled LM latency estimates.')
if __name__=='__main__':
    result=solve_row(json.load(open(sys.argv[1])))
    with open(sys.argv[2],'w') as f:json.dump(result,f,indent=2)
