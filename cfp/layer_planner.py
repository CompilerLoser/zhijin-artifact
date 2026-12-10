"""Eight executable whole-layer assignments; real row->row boundary conversions.
Restricted supported decoder adapter. Grouping proof comes from producer AST.
"""
import itertools,json,math,sys
import numpy as np
from scipy.optimize import milp,Bounds,LinearConstraint
from cfp.analysis import derive
from cfp.costing import access,own,linear

def window_rows(lengths,p,window):
    n=sum(lengths);starts=[];s=0
    for length in lengths:starts.extend([s]*length);s+=length
    needed=[set() for _ in range(p)]
    for i in range(n):needed[own(i,n,p)].update(range(max(starts[i],i-window+1),i+1))
    send=[0]*p;recv=[0]*p
    for r,ids in enumerate(needed):
        for i in ids:
            q=own(i,n,p)
            if q!=r:recv[r]+=1;send[q]+=1
    return dict(send=send,recv=recv,max_rows=max(send+recv))

def components(req,q,a,i):
    p=req['world'];prof=req['profile'];cfg=req['configuration'];rows=[]
    for lengths in req['samples']:
        n=sum(lengths);m=sum(v//4 for v in lengths);queries=math.ceil(n/p) if q=='row' else n
        # Local reference microprofile includes both compressors and local score
        # domain. Remove those estimates before adding the actual distributed work.
        local=max(0.,linear(prof,'reference',queries)-linear(prof,'compute_attention',queries/4)-linear(prof,'compute_indexer',queries/4)-linear(prof,'score',queries*queries/4))
        local+=linear(prof,'score',queries*m)
        parts={'local_query_mhc_moe':local,'optimizer_and_parameter_sync':prof['common_ms']}
        if q=='replicated':
            parts['shared_input_values_and_reverse']=linear(prof,'fetch_input',math.ceil(n*(p-1)/p))
            parts['token_metadata_forward']=linear(prof,'token',math.ceil(n*(p-1)/p))
        else:
            w=window_rows(lengths,p,cfg['window'])
            parts['window_halo_forward_reverse']=linear(prof,'fetch_window',w['max_rows'])
        for name,g,dim in [('attention',a,cfg['head_dim']),('indexer',i,cfg['index_dim'])]:
            s=access(lengths,p,g)
            # Replicated query plan reads locally from normalized full-input copy.
            parts[name+'_source_fetch']=linear(prof,'fetch_source',max(s['source_send']+s['source_recv'])) if q=='row' else prof['local_index_ms']
            parts[name+'_compress']=linear(prof,'compute_'+name,max(max(s['population']),max(s['source_unique'])/4))
            effective_rows=max(max(s['population'])*(p-1),m-min(s['population']))*p/(p-1)
            parts[name+'_shared_kv_forward_reverse']=linear(prof,'gather_'+name,effective_rows)
        rows.append(dict(lengths=lengths,parts=parts,ms=sum(parts.values())))
    return sum(r['ms'] for r in rows)/len(rows),rows

def memory(req,q):
    c=req['configuration'];n=req['domain']['max_tokens'];p=req['world'];m=n//4
    local=math.ceil(n/p) if q=='row' else n
    # Conservative sum of simultaneous saved activations and scratch/adjoints.
    # Includes MoE appearances, mHC, score matrix, both compression records and
    # full-flat reverse collective. No mean group-population bound.
    params=req['parameter_elements']*4*5
    query=local*(c['hc_mult']*c['width']*24+c['active_experts']*c['expert_width']*8+c['heads']*c['head_dim']*(c['window']+c['top_k'])*6)*4
    scores=local*m*4*2
    compression=n*c['width']*4*6+m*8*(c['head_dim']+c['index_dim'])*4*6+m*(c['head_dim']+c['index_dim'])*4*8
    boundary=n*c['hc_mult']*c['width']*4*(4 if q=='replicated' else 1)
    return req['domain']['runtime_reserve_bytes']+params+query+scores+compression+boundary

def solve(req):
    proof=derive(req['source'])
    candidates=[]
    for q,a,i in itertools.product(['row','replicated'],['flat','grouped'],['flat','grouped']):
        cost,details=components(req,q,a,i)
        candidates.append(dict(query=q,attention_compression=a,indexer_compression=i,world=req['world'],estimated_ms=cost,
            estimated_peak_bytes=memory(req,q),samples=details,
            shared_conversions=['attention_valid_KV','indexer_valid_KV']+(['input_rows_to_replicated'] if q=='replicated' else ['window_halo'])))
    # One-hot executable combinations with explicit marginals for three graph
    # decisions; exact conversion activations linked to query-layout marginal.
    n=8;names=[f'z{k}' for k in range(n)]+['query_row','query_replicated','attn_flat','attn_grouped','idx_flat','idx_grouped','input_conversion','window_conversion','attn_kv_conversion','idx_kv_conversion']
    ix={v:k for k,v in enumerate(names)};matrix=[];lb=[];ub=[]
    def eq(d,value):
        row=np.zeros(len(names))
        for k,v in d.items():row[ix[k]]=v
        matrix.append(row);lb.append(value);ub.append(value)
    eq({f'z{k}':1 for k in range(n)},1)
    for field,prefix,opts in [('query','query',['row','replicated']),('attention_compression','attn',['flat','grouped']),('indexer_compression','idx',['flat','grouped'])]:
        for option in opts:eq({prefix+'_'+option:1,**{f'z{k}':-1 for k,v in enumerate(candidates) if v[field]==option}},0)
    eq({'input_conversion':1,'query_replicated':-1},0);eq({'window_conversion':1,'query_row':-1},0)
    eq({'attn_kv_conversion':1},1);eq({'idx_kv_conversion':1},1)
    upper=np.ones(len(names))
    for k,v in enumerate(candidates):
        if v['estimated_peak_bytes']>req['domain']['budget_bytes']:upper[k]=0
    costs=np.zeros(len(names));costs[:n]=[v['estimated_ms'] for v in candidates]
    answer=milp(costs,integrality=np.ones(len(names)),bounds=Bounds(0,upper),constraints=LinearConstraint(matrix,lb,ub),options={'time_limit':5.})
    assert answer.x is not None,answer.message
    chosen=int(np.argmax(answer.x[:n]));feasible=[v for k,v in enumerate(candidates) if upper[k]]
    assert abs(answer.fun-min(v['estimated_ms'] for v in feasible))<1e-6
    return dict(selected=candidates[chosen],candidates=candidates,relation=proof,
        graph=['row_input','entry_layout','local_mHC_norm','window_projection_and_supply','attention_compression','indexer_compression','shared_KV_interfaces','local_queries_topk_attention_KL','local_mHC_MoE','row_output'],
        source_interface='contiguous input/output rows; replicated parameters',solver_status=int(answer.status),exhaustive_optimum_checked=True,
        method='tiny MILP with executable combination factors; additive calibrated approximation, no scheduling search',
        limitations='Supported DSK adapter, not arbitrary graph capture. No feature/expert/PP choices. Calibration extrapolation and sequential cost approximation require measured ranking checks.')
if __name__=='__main__':
    req=json.load(open(sys.argv[1]));result=solve(req)
    with open(sys.argv[2],'w') as f:json.dump(result,f,indent=2)
