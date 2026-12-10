"""Fixed per-type CSA/HCA research Plan loading; no mesh search."""
import json,hashlib
from pathlib import Path
from cfp.configuration import identity
from models.dsk_row import LayerPlan
def load_plans(c,world,csa_path,hca_path,mode='full',max_tokens=4096,ratios=(4,128)):
 raw=[];plans=[];sources=[]
 assert all(r in (4,128) for r in ratios)
 for i,ratio in enumerate(ratios):
  path=csa_path if ratio==4 else hca_path
  path=Path(path);data=path.read_bytes();item=json.loads(data);selected=item[mode]
  layer_c=dict(c)
  if ratio==128:layer_c['compress_ratio']=128
  assert all(selected['identity'][k]==v for k,v in identity(layer_c,world).items())
  assert selected['identity']['kernel']=='FP32 eager full-layer YaRN'
  assert selected['identity'].get('max_tokens',4096)>=max_tokens, 'Plan profile domain too small'
  plan=LayerPlan(**selected['selected']);assert plan.world==world
  recipe=selected['identity']['recipe']
  if ratio==4:
   assert recipe in ('dsk-csa4-rowowner-projection-feature-bank-v1','dsk-csa4-joint-exclusive-phases-v1')
   assert plan.query in (['row','replicated'] if recipe=='dsk-csa4-joint-exclusive-phases-v1' else ['row'])
  else:
   assert recipe=='dsk-hca128-rowowner-projection-feature-bank-v1' and selected['identity']['ratio']==128
   assert plan.query=='row' and plan.indexer_compression=='none'
  raw.append(item);plans.append(plan);sources.append(dict(layer=i,ratio=ratio,path=str(path),sha256=hashlib.sha256(data).hexdigest()))
 return plans,raw,sources
