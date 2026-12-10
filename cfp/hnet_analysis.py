"""Restricted semantic adapter: propagate identity through a dynamic filter.
These operator declarations are a trusted boundary, not arbitrary Python capture.
Neither document members nor Router decisions are stored in the graph/Plan.
"""
from dataclasses import dataclass,asdict

@dataclass(frozen=True)
class Op:
    name:str
    kind:str
    source:str
    preserves:tuple=()
    access_key:str=''
    reset_key:str=''

GRAPH=(Op('probability','adjacent','tokens',('document',),'document','document'),
       Op('selected','filter','tokens',('document',)),
       Op('latent','causal_attention','selected',('document',),'document','document'),
       Op('ema','prefix_scan','latent',('document',),'document','document'),
       Op('restored','repeat_gather','ema',('document',),'document','document'))

def derive(graph=GRAPH):
    identities={'tokens':{'document'}};constraints=[]
    for op in graph:
        carried=identities[op.source].intersection(op.preserves)
        if op.access_key:
            assert op.access_key in carried,(op.name,'access lacks shared identity')
            if op.kind in ('prefix_scan','causal_attention','repeat_gather','adjacent'):
                assert op.reset_key==op.access_key,(op.name,'cross-group dependence')
            constraints.append(dict(operator=op.name,key=op.access_key,kind=op.kind))
        identities[op.name]=carried
    keys=set.intersection(*(identities[n] for n in ('selected','latent','ema','restored')))
    keys.intersection_update(c['key'] for c in constraints)
    assert keys=={'document'}
    return dict(grouping_keys=sorted(keys),constraints=constraints,operators=[asdict(o) for o in graph],
        obligations=['Router forces document starts','Select retains original order and document IDs',
                     'EMA and RoPE reset per document','Restore selects most recent boundary in same document'],
        dynamic=['boundary_mask','selected_global_token_ids','selected_counts','restore_inverse'],
        scope='trusted H-Net operator semantic adapter; shared identity propagation, not generic capture')
