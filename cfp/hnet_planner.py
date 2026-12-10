"""Two H-Net compute nodes, one local layout factor, shared identity conversion."""
import sys,json,itertools,math
import numpy as np
from scipy.optimize import milp,Bounds,LinearConstraint,nnls
from cfp.hnet_analysis import derive


def estimate(points,n):
    if not n:return points[0]["ms"] if points[0]["rows"]==0 else 0.
    # Small local block calibration; interpolation/extrapolation is approximate.
    if len(points)==3:
        a=np.array([[1,v['rows'],v['rows']**2] for v in points]);b=np.array([v['ms'] for v in points]);c=nnls(a,b)[0]
        return max(0.,float(c@[1,n,n*n]))
    # Noisy short profiles may fall with size. Do not extrapolate a negative
    # slope into free large-message/large-scan execution. Fit nonnegative terms.
    a=np.array([[1,v['rows']] for v in points]);b=np.array([v['ms'] for v in points])
    coefficient=nnls(a,b)[0]
    return float(coefficient@[1,n])


def access(sample,p):
    lengths=sample['lengths'];ids=sample['selected_ids'];counts=sample['counts'];n=sum(lengths);m=len(ids)
    docs=[]
    for d,count in enumerate(counts):docs.extend([d]*count)
    own=lambda i,total:min(p-1,i//math.ceil(total/p))
    groups=[[j for j,d in enumerate(docs) if own(d,len(lengths))==r] for r in range(p)]
    allrows=list(range(m));needs={'replicated':[allrows]*p,'grouped':groups}
    def traffic(requests,source_owners):
        send=[0]*p;recv=[0]*p
        for r,rows in enumerate(requests):
            for j in rows:
                owner=source_owners[j]
                if owner!=r:send[owner]+=1;recv[r]+=1
        return max(send+recv),dict(send=send,recv=recv)
    source=[own(i,n) for i in ids];compressed_owner=[own(d,len(lengths)) for d in docs]
    supply={k:traffic(v,source) for k,v in needs.items()}
    restore=[set() for _ in range(p)];j=0
    for token in range(n):
        while j+1<m and ids[j+1]<=token:j+=1
        restore[own(token,n)].add(j)
    return dict(supply=supply,transition=traffic(needs['replicated'],compressed_owner),restore=traffic(restore,compressed_owner),
        grouped_documents=[[counts[d] for d in range(len(lengths)) if own(d,len(lengths))==r] for r in range(p)],counts=counts)


def solve(req):
    assert req['profile']['identity']==dict(world=req['world'],width=16,heads=2,precision='float32',kernel=req['kernel_identity'])
    proof=derive();prof=req['profile'];costs=[];details=[]
    for sample in req['samples']:
        a=access(sample,req['world']);cost={}
        for layout in ['replicated','grouped']:
            partitions=[a['counts']] if layout=='replicated' else a['grouped_documents']
            cost['x_latent_'+layout]=max(sum(estimate(prof['latent'],n) for n in counts) for counts in partitions)+estimate(prof['fetch16'],a['supply'][layout][0])
            # Official scan packs all local documents in ONE seq_idx-aware launch.
            # The Python reference performed a per-document loop instead.
            ema_points=[prof['ema'][0],prof['ema'][-1]]
            if req['kernel_identity'].startswith('mamba-chunk-scan'):
                ema_compute=max(estimate(ema_points,sum(counts)) for counts in partitions)
            else:
                ema_compute=max(sum(estimate(ema_points,n) for n in counts) for counts in partitions)
            cost['x_ema_'+layout]=ema_compute+estimate(prof['fetch1'],a['supply'][layout][0])
        for l,e in itertools.product(['replicated','grouped'],repeat=2):cost[f'z_{l}_{e}']=0.
        cost['y_latent_group_to_rep']=estimate(prof['fetch16'],a['transition'][0])
        cost['y_group_restore']=estimate(prof['fetch16'],a['restore'][0])
        cost['y_shared_membership']=prof['membership_ms']
        costs.append(cost);details.append(a)
    c={k:sum(v[k] for v in costs)/len(costs) for k in costs[0]};names=list(c);ix={s:i for i,s in enumerate(names)}
    rows=[];lo=[];hi=[]
    def eq(terms,value):
        r=np.zeros(len(names))
        for name,v in terms.items():r[ix[name]]=v
        rows.append(r);lo.append(value);hi.append(value)
    for node in ['latent','ema']:eq({f'x_{node}_grouped':1,f'x_{node}_replicated':1},1)
    for l in ['replicated','grouped']:eq({f'z_{l}_grouped':1,f'z_{l}_replicated':1,'x_latent_'+l:-1},0)
    for e in ['replicated','grouped']:eq({f'z_grouped_{e}':1,f'z_replicated_{e}':1,'x_ema_'+e:-1},0)
    eq({'y_latent_group_to_rep':1,'z_grouped_replicated':-1},0)
    eq({'y_group_restore':1,'x_ema_grouped':-1},0)
    # Router mask/selected IDs are consumed by X Select, probability Select and
    # Restore. Materialize this one metadata conversion exactly once.
    eq({'y_shared_membership':1},1)
    n=req['domain']['max_tokens'];width=16
    # Worst-case one document/all selected. No balanced-document memory promise.
    bound=2*1024**3+req['parameter_elements']*20+n*width*4*64+2*n*n*4*3
    assert bound<=req['domain']['budget_bytes'],'Conservative core memory exceeds budget'
    result=milp([c[k] for k in names],integrality=np.ones(len(names)),bounds=Bounds(0,1),constraints=LinearConstraint(rows,lo,hi))
    assert result.x is not None,result.message
    chosen={k for k,v in zip(names,result.x) if v>.5}
    l='grouped' if 'x_latent_grouped' in chosen else 'replicated';e='grouped' if 'x_ema_grouped' in chosen else 'replicated'
    # Post-solve enumeration is a CPU oracle only, not the selection formulation.
    oracle=[]
    for a,b in itertools.product(['replicated','grouped'],repeat=2):
        score=c['x_latent_'+a]+c['x_ema_'+b]+c['y_shared_membership']
        if a=='grouped' and b=='replicated':score+=c['y_latent_group_to_rep']
        if b=='grouped':score+=c['y_group_restore']
        oracle.append(dict(latent=a,ema=b,estimated_ms=score))
    assert abs(result.fun-min(v['estimated_ms'] for v in oracle))<1e-6
    return dict(selected=dict(organization=l,ema_organization=e,world=req['world'],grouping_key='document',kernel_identity=req['kernel_identity']),estimated_ms=float(result.fun),
        variables=names,selected_variables=sorted(chosen),coefficients=c,access=details,oracle=oracle,analysis=proof,
        domain=req['domain'],conservative_peak_bytes=bound,
        scope='H-Net dynamic core, two node layouts plus local factor and conversion variables; excludes outer Mamba/LM',
        limitations='Cost omits common router/residual/parameter synchronization; approximate block fits; fixed width16/head2/FP32. No performance guarantee.')

if __name__=='__main__':
    result=solve(json.load(open(sys.argv[1])));open(sys.argv[2],'w').write(json.dumps(result,indent=2))
