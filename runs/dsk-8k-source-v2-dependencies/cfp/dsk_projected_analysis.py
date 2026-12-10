from cfp.analysis import derive
def feature_legal(c,dim,world):
 if dim%world or c['rope_dim']>dim or c['rope_dim']%2:return False
 start=dim-c['rope_dim'];d=dim//world
 return all((max(r*d,start)-start)%2==0 and (min((r+1)*d,dim)-start)%2==0 for r in range(world) if (r+1)*d>start)
def analyze(source,c,world):
 relation=derive(source)
 return dict(relation=relation,projection='pointwise kv/gate projection preserves source token/document identity; placed once on original row owner for every candidate',
  candidates={chain:['flat','grouped']+(['feature'] if feature_legal(c,c[dim],world) else []) for chain,dim in [('attention','head_dim'),('indexer','index_dim')]},
  feature_obligations=['dimension divides stage SPMD width','each rotary pair local','use actual layer YaRN frequency and end_position-3','cross-feature RMS statistic and adjoint SUM'],
  query_domain=['row'],output='replicated valid KV bank shared by all local consumers',indexer_source='input detached; projection parameters remain differentiable')

