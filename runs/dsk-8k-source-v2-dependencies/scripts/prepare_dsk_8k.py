import os,json
from pathlib import Path
import torch
import torch.distributed as dist
from scripts.bench_dsk_local import setup,ROOT
from scripts.dsk_pipeline_inputs import load_settings
from scripts.dsk_joint_projected_profile import calibrate
from scripts.dsk_hca_profile_domain import calibrate as calibrate_hca
from models.dsk_lm import DSKLM
from models.dsk_row import LayerPlan
def run():
 rank,world,c,out=setup('dsk-8k');assert world==4;maxn=8192
 packs=load_settings(['calibration_default8192','measurement_default8192'],maxn);cal,measurement=packs
 model=DSKLM(c,cal['lengths'],True,ratios=[4,128],max_tokens=maxn);budgets={}
 for q in ['row','replicated']:
  plans=[LayerPlan(q,'feature','feature',world),LayerPlan('row','feature','none',world)]
  budgets[q]=model.budget(maxn,world,plans,mode='training')
  assert budgets[q]['per_rank_bound_bytes']<=min(36*1024**3,torch.cuda.get_device_properties(rank).total_memory)
 oracle=model.budget(sum(measurement['lengths']),world,[LayerPlan('row','feature','feature',world),LayerPlan('row','feature','none',world)],mode='validation')
 assert oracle['per_rank_bound_bytes']>36*1024**3,'Harness uses explicitly training-only scope when oracle budget unsafe'
 if rank==0:
  (out/'budget-and-scope.json').write_text(json.dumps(dict(max_tokens=maxn,budgets=budgets,oracle_estimate=oracle,validation='SKIPPED_UNSAFE_ORACLE_BUDGET; numerical evidence remains1785524 small640/1082, no8K numerical certificate',inputs=[{k:v for k,v in b.items() if k!='tokens'} for b in packs]),indent=2))
 bounds={q:b['per_rank_bound_bytes'] for q,b in budgets.items()};snapshot=Path(os.environ['DSK_SNAPSHOT'])
 planning=calibrate(c,ROOT,out,snapshot,setting='calibration_default8192',max_tokens=maxn,memory_bounds=bounds)
 calibrate_hca(model.layers[1],cal['lengths'],cal['document_ids'],out,snapshot,ROOT,bounds['row'],maxn)
 if rank==0:print('8K domain profiles ready',out,planning['full']['selected'],flush=True)
 dist.destroy_process_group()
if __name__=='__main__':run()
