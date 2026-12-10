"""Node/local-factor MILP for the supported DSK layer (no whole-plan z variable)."""
import itertools,json,math,sys
import numpy as np
from scipy.optimize import milp,Bounds,LinearConstraint
from cfp.analysis import derive
from cfp.costing import access,linear
from cfp.layer_planner import memory,components,window_rows


def factors(req):
    c=req['configuration'];p=req['world'];profile=req['profile']
    from cfp.configuration import identity
    assert profile['identity']==identity(c,p),'Configuration/precision/world must match calibration'
    samples=[]
    for lengths in req['samples']:
        n=sum(lengths);m=sum(v//4 for v in lengths);cost={}
        for q in ['row','replicated']:
            queries=math.ceil(n/p) if q=='row' else n
            local=max(0.,linear(profile,'reference',queries)-linear(profile,'compute_attention',queries/4)-linear(profile,'compute_indexer',queries/4)-linear(profile,'score',queries*queries/4))
            cost['x_query_'+q]=local+linear(profile,'score',queries*m)+profile['common_ms']
        cost['y_input']=linear(profile,'fetch_input',math.ceil(n*(p-1)/p))+linear(profile,'token',math.ceil(n*(p-1)/p))
        cost['y_window']=linear(profile,'fetch_window',window_rows(lengths,p,c['window'])['max_rows'])
        for chain,dim in [('attention',c['head_dim']),('indexer',c['index_dim'])]:
            for g in ['flat','grouped']:
                a=access(lengths,p,g)
                cost[f'x_{chain}_{g}']=linear(profile,'compute_'+chain,max(max(a['population']),max(a['source_unique'])/4))
                effective=max(max(a['population'])*(p-1),m-min(a['population']))*p/(p-1)
                cost[f'y_{chain}_{g}_kv']=linear(profile,'gather_'+chain,effective)
                cost[f'z_{chain}_row_{g}']=linear(profile,'fetch_source',max(a['source_send']+a['source_recv']))
                cost[f'z_{chain}_replicated_{g}']=profile['local_index_ms']
        samples.append(cost)
    averaged={k:sum(s[k] for s in samples)/len(samples) for k in samples[0]}
    return averaged,samples


def activation(q,a,i):
    active={'x_query_'+q,'y_window' if q=='row' else 'y_input'}
    for chain,g in [('attention',a),('indexer',i)]:
        active.update([f'x_{chain}_{g}',f'z_{chain}_{q}_{g}',f'y_{chain}_{g}_kv'])
    return active


def solve(req):
    proof=derive(req['source']);costs,samples=factors(req)
    names=list(costs);index={n:i for i,n in enumerate(names)};rows=[];lower=[];upper=[]
    def eq(values,target):
        row=np.zeros(len(names))
        for name,value in values.items():row[index[name]]=value
        rows.append(row);lower.append(target);upper.append(target)
    eq({'x_query_row':1,'x_query_replicated':1},1)
    for chain in ['attention','indexer']:
        eq({f'x_{chain}_flat':1,f'x_{chain}_grouped':1},1)
        # Local q-layout/compression pair marginals. No entire-layer combinations.
        for q in ['row','replicated']:
            eq({f'z_{chain}_{q}_flat':1,f'z_{chain}_{q}_grouped':1,'x_query_'+q:-1},0)
        for g in ['flat','grouped']:
            eq({f'z_{chain}_row_{g}':1,f'z_{chain}_replicated_{g}':1,f'x_{chain}_{g}':-1},0)
            # Both query layouts require this compressed bank in the same flat
            # replicated interface. All matching uses share exactly one exit.
            eq({f'y_{chain}_{g}_kv':1,f'x_{chain}_{g}':-1},0)
    eq({'y_input':1,'x_query_replicated':-1},0)
    eq({'y_window':1,'x_query_row':-1},0)
    bound=np.zeros(len(names))
    for q in ['row','replicated']:bound[index['x_query_'+q]]=memory(req,q)
    rows.append(bound);lower.append(-np.inf);upper.append(req['domain']['budget_bytes'])
    result=milp(np.array([costs[n] for n in names]),integrality=np.ones(len(names)),bounds=Bounds(0,1),constraints=LinearConstraint(rows,lower,upper),options={'time_limit':5.})
    assert result.x is not None,result.message
    picked={n for n,v in zip(names,result.x) if v>.5}
    q='row' if 'x_query_row' in picked else 'replicated'
    a='flat' if 'x_attention_flat' in picked else 'grouped'
    i='flat' if 'x_indexer_flat' in picked else 'grouped'
    assert picked==activation(q,a,i)
    # Eight complete assignments are evaluated AFTER solving, as CPU oracle only.
    candidates=[]
    for cq,ca,ci in itertools.product(['row','replicated'],['flat','grouped'],['flat','grouped']):
        score,details=components(req,cq,ca,ci)
        factor_score=sum(costs[n] for n in activation(cq,ca,ci))
        assert abs(score-factor_score)<1e-6
        candidates.append(dict(query=cq,attention_compression=ca,indexer_compression=ci,world=req['world'],estimated_ms=score,
            estimated_peak_bytes=memory(req,cq),samples=details,
            shared_conversions=['attention_valid_KV','indexer_valid_KV']+(['input_rows_to_replicated'] if cq=='replicated' else ['window_halo'])))
    feasible=[v for v in candidates if v['estimated_peak_bytes']<=req['domain']['budget_bytes']]
    assert abs(result.fun-min(v['estimated_ms'] for v in feasible))<1e-6
    selected=next(v for v in candidates if (v['query'],v['attention_compression'],v['indexer_compression'])==(q,a,i))
    return dict(selected=selected,candidates=candidates,relation=proof,variables=names,selected_variables=sorted(picked),coefficients=costs,
        solver_status=int(result.status),exhaustive_optimum_checked=True,
        graph=['row_input','query_layout','attention_compression','indexer_compression','shared_KV_interfaces','local_attention_KL_MoE','row_output'],
        method='3 node choices x, 2 local pair factors z, shared conversion y; 8 complete assignments used only after MILP as oracle',
        calibrated_dimensions=req['profile']['identity'],
        limitations='Single supported DSK adapter; approximate additive cost and conservative memory. No arbitrary capture, feature/expert/PP search.')

if __name__=='__main__':
    request=json.load(open(sys.argv[1]));out=solve(request)
    with open(sys.argv[2],'w') as f:json.dump(out,f,indent=2)
