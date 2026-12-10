"""Two-node MILP with node x, edge factors z, exact-OR shared materialization y.
Uncalibrated communication-volume objective ONLY; not time/profile prediction.
Current row interfaces deliberately make factors separable. No joint-win claim.
"""
import json,sys
import numpy as np
from scipy.optimize import milp,Bounds,LinearConstraint
from cfp.blt_analysis import derive,access


def solve(request):
    if 'global_profiles' in request:return solve_global(request)
    world=request['world'];width=request.get('width',16);samples=request['calibration_fixtures'];window=request.get('window',2)
    nodes=['encoder','decoder'];opts=['flat','grouped'];names=[];cost={};stats={}
    for node in nodes:
        for opt in opts:
            x=f'x:{node}:{opt}';names.append(x);cost[x]=0.
            rows=[access(derive(s['lengths'],s['patches'],window),node,opt,world) for s in samples];stats[x]=rows
            for edge,key in [('source','source_remote_total'),('regroup','query_regroup_rows'),('exit','output_row_conversion_rows')]:
                z=f'z:{node}:{opt}:{edge}';names.append(z)
                # Each payload row forward + matching adjoint (FP32). Includes
                # output restoration/query Regroup; request IDs cost below.
                count=sum(r[key] for r in rows)/len(rows)
                cost[z]=count*(2*width*4+8)
    row_mode='cross_profile_ms' in request
    names+=['y:patch_replicate'] if row_mode else ['y:shared_tokens','y:patch_replicate','y:decoder_replicate']
    nt=sum(sum(s['lengths']) for s in samples)/len(samples);np_=sum(sum(map(len,s['patches'])) for s in samples)/len(samples)
    cost['y:shared_tokens']=nt*8*(world-1)
    # Ordinary row->replicated activation gather + reverse adjoint logical payload;
    # allreduce ring-equivalent volume, not measured link traffic.
    cost['y:patch_replicate']=np_*(world-1)*(3*width*4+8)
    cost['y:decoder_replicate']=nt*(world-1)*(3*width*4+8)
    units='proxy_bytes'
    if 'cross_profile_ms' in request:
        # Actual whole-cross forward+reverse measurements include its source,
        # Regroup and exit costs: charge ONCE at x, not again at z.
        cost={n:0. for n in names};units='variable_cross_ms'
        for node in nodes:
            for opt in opts:cost[f'x:{node}:{opt}']=request['cross_profile_ms'][node][opt]
    ix={n:i for i,n in enumerate(names)};rows=[];lo=[];hi=[]
    def add(c,l,h):
        a=np.zeros(len(names))
        for n,v in c.items():a[ix[n]]=v
        rows.append(a);lo.append(l);hi.append(h)
    for node in nodes:
        add({f'x:{node}:{o}':1 for o in opts},1,1)
        for opt in opts:
            for edge in ['source','regroup','exit']:
                # Other endpoint is fixed row interface, hence local factor = x.
                add({f'z:{node}:{opt}:{edge}':1,f'x:{node}:{opt}':-1},0,0)
    materializations=[('y:patch_replicate',[f'x:{n}:{o}' for n in nodes for o in opts])] if row_mode else [('y:shared_tokens',[f'x:{n}:{o}' for n in nodes for o in opts]),('y:patch_replicate',[f'x:encoder:{o}' for o in opts]),('y:decoder_replicate',[f'x:decoder:{o}' for o in opts])]
    for y,users in materializations:
        for x in users:add({y:1,x:-1},0,np.inf)
        add({y:1,**{x:-1 for x in users}},-np.inf,0)
    answer=milp(np.array([cost[n] for n in names]),integrality=np.ones(len(names)),bounds=Bounds(0,1),constraints=LinearConstraint(rows,lo,hi),options={'time_limit':5.})
    if answer.x is None:raise RuntimeError(answer.message)
    chosen={n:v for n,v in zip(names,answer.x) if v>.5}
    selected=[next(o for o in opts if f'x:{n}:{o}' in chosen) for n in nodes]
    tests=[{n:access(derive(s['lengths'],s['patches'],window),n,o,world) for n,o in zip(nodes,selected)} for s in request.get('heldout_fixtures',[])]
    return dict(organizations=selected,window=window,active_variables=list(chosen),objective_value=float(answer.fun),objective_units=units,executable_plan=dict(runtime='cfp.runtime.blt_row.train_step',organizations=selected,window=window,world=world),factor_costs=cost,calibration_stats=stats,heldout_stats=tests,
        graph=('row tokens/embedding -> row encoder+halo -> encoder cross -> patch gather/replicated global -> decoder cross -> row decoder+halo/LM' if row_mode else 'shared token gather -> replicated encoder -> encoder cross -> patch gather/global -> decoder cross -> byte gather/decoder'),
        relation=derive(samples[0]['lengths'],samples[0]['patches'],window)['relation'],
        scope='artificial fixtures; no representative entropy/general frontend; fixed ROW endpoints make choices separable; measured mode optimizes cross phases only, common halo/global/parameter costs omitted constants; one calibration sample is noisy, no full-step speed prediction',status=int(answer.status))

def solve_global(request):
    """Three executable nodes; global-output/decoder layout is a local pair factor."""
    prof=request['global_profiles'];names=[];cost={}
    mode=request.get('candidate_mode','full')
    if mode not in ('full','flat-only'):raise ValueError('unknown candidate_mode')
    cross=['flat'] if mode=='flat-only' else ['flat','grouped']
    domains={'encoder':cross,'global':['row','replicated'],'decoder':cross}
    for node,opts in domains.items():
        for opt in opts:
            name=f'x:{node}:{opt}';names.append(name)
            cost[name]=prof['encoder'][opt] if node=='encoder' else prof['global'][opt] if node=='global' else 0.
    for g in domains['global']:
        for d in domains['decoder']:
            name=f'z:global_decoder:{g}:{d}';names.append(name);cost[name]=prof['decoder'][g][d]
    names.append('y:global_patch_replica');cost['y:global_patch_replica']=prof['global_materialize']
    ix={n:i for i,n in enumerate(names)};rows=[];bounds=[]
    def eq(items,target):
        row=np.zeros(len(names))
        for n,v in items.items():row[ix[n]]=v
        rows.append(row);bounds.append(target)
    for node,opts in domains.items():eq({f'x:{node}:{o}':1 for o in opts},1)
    for g in domains['global']:eq({**{f'z:global_decoder:{g}:{d}':1 for d in domains['decoder']},f'x:global:{g}':-1},0)
    for d in domains['decoder']:eq({**{f'z:global_decoder:{g}:{d}':1 for g in domains['global']},f'x:decoder:{d}':-1},0)
    eq({'y:global_patch_replica':1,'x:global:replicated':-1},0)
    lower=list(bounds);upper=list(bounds)
    if 'global_memory_envelope_bytes' in request:
        row=np.zeros(len(names))
        for g in domains['global']:row[ix[f'x:global:{g}']]=request['global_memory_envelope_bytes'][g]
        rows.append(row);lower.append(-np.inf);upper.append(request['memory_budget_bytes'])
    result=milp(np.array([cost[n] for n in names]),integrality=np.ones(len(names)),bounds=Bounds(0,1),constraints=LinearConstraint(rows,lower,upper),options={'time_limit':5.})
    assert result.x is not None,result.message
    active=[n for n,v in zip(names,result.x) if v>.5]
    choice={node:next(o for o in opts if f'x:{node}:{o}' in active) for node,opts in domains.items()}
    return dict(candidate_mode=mode,configuration=request.get('configuration'),configuration_sha256=request.get('configuration_sha256'),global_stack_layers=request.get('configuration',{}).get('global_layers',1),memory_budget_bytes=request.get('memory_budget_bytes'),global_memory_envelope_bytes=request.get('global_memory_envelope_bytes'),organizations=[choice['encoder'],choice['decoder']],global_strategy=choice['global'],active_variables=active,factor_costs=cost,objective_value=float(result.fun),objective_units='measured_variable_phase_ms',
        executable_plan=dict(organizations=[choice['encoder'],choice['decoder']],global_strategy=choice['global'],gradient_mode='bucket'),
        relation=derive(request['calibration_fixtures'][0]['lengths'],request['calibration_fixtures'][0]['patches'],request.get('window',2))['relation'],
        scope='Three nodes x; global-output/decoder local factors z; actual patch replica materialization y. Encoder exits row. Replicated global -> decoder local source read, row global -> deduplicated source fetch. Actual phase profile on artificial calibration only; common byte halos/head/optimizer omitted constants, not fullstep prediction.',status=int(result.status))

if __name__=='__main__':
    request=json.load(open(sys.argv[1]));out=solve(request)
    with open(sys.argv[2],'w') as f:json.dump(out,f,indent=2)
    print(out['organizations'],out['objective_value'])
