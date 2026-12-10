"""Small MILP over grouping, two consumer shardings and exact-OR shared exits.
Run using existing cfp-reference Python (SciPy/HiGHS), no GPU environment mutation.
"""
import itertools,json,sys
import numpy as np
from scipy.optimize import milp,Bounds,LinearConstraint
from cfp.analysis import derive
from cfp.costing import coefficients,memory_coefficients

def solve(request):
    relation=derive(request['source'])
    costs,stats=coefficients(request['samples'],request['world'],request['profile'])
    fixed,memory=memory_coefficients(request['domain'],request['world'],request['width'],request['dim'])
    branches=request.get('num_consumers',2)
    names=['g_flat','g_grouped']+[f'c{b}_{i}' for b in range(branches) for i in ['row','replicated']]+['y_flat_replicated','y_grouped_row','y_grouped_replicated']
    ix={n:i for i,n in enumerate(names)};rows=[];low=[];high=[]
    def constraint(coeff,lo,hi):
        row=np.zeros(len(names))
        for k,v in coeff.items():row[ix[k]]=v
        rows.append(row);low.append(lo);high.append(hi)
    for opts in [('g_flat','g_grouped')]+[(f'c{b}_row',f'c{b}_replicated') for b in range(branches)]:constraint(dict.fromkeys(opts,1),1,1)
    for b,i in enumerate(request.get('required_interfaces',[])):
        if i is not None:constraint({f'c{b}_{i}':1},1,1)
    for g,interface in [('flat','replicated'),('grouped','row'),('grouped','replicated')]:
        y=f'y_{g}_{interface}';gn='g_'+g
        for b in range(branches):constraint({y:1,gn:-1,f'c{b}_{interface}':-1},-1,np.inf)
        constraint({y:1,gn:-1},-np.inf,0)
        constraint({y:1,**{f'c{b}_{interface}':-1 for b in range(branches)}},-np.inf,0)
    constraint({n:memory[n] for n in names},-np.inf,request['domain']['budget_bytes']-fixed)
    c=np.array([costs[n] for n in names])
    sol=milp(c,integrality=np.ones(len(names)),bounds=Bounds(0,1),constraints=LinearConstraint(rows,low,high),options={'time_limit':5.0})
    assert sol.x is not None,sol.message
    feasible=[]
    for choices in itertools.product(['flat','grouped'],*([['row','replicated']]*branches)):
        g=choices[0];interfaces=choices[1:]
        if any(i is not None and interfaces[b]!=i for b,i in enumerate(request.get('required_interfaces',[]))):continue
        selected={'g_'+g}|{f'c{b}_{i}' for b,i in enumerate(interfaces)}
        for interface in set(interfaces):
            if g=='grouped' or interface=='replicated':selected.add(f'y_{g}_{interface}')
        peak=fixed+sum(memory[n] for n in selected)
        if peak<=request['domain']['budget_bytes']:
            feasible.append(dict(organization=g,consumers=list(interfaces),cost_ms=sum(costs[n] for n in selected),peak_bound_bytes=peak,active=sorted(selected)))
    feasible.sort(key=lambda x:x['cost_ms'])
    assert abs(sol.fun-feasible[0]['cost_ms'])<1e-7
    picked={n for n,x in zip(names,sol.x) if x>.5}
    chosen=next(f for f in feasible if set(f['active'])==picked)
    return dict(relation=relation,selected=chosen,all_feasible=feasible,costs=costs,access_samples=stats,domain=request['domain'],
        solve_status=int(sol.status),solve_message=sol.message,exhaustive_check=f'same optimum across {len(feasible)} feasible combinations',
        scope='compression subgraph only; fixed row-sharded source; approximate additive measured primitive costs; no decoder capture')

if __name__=='__main__':
    request=json.load(open(sys.argv[1])); result=solve(request)
    with open(sys.argv[2],'w') as f:json.dump(result,f,indent=2)
