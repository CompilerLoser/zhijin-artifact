from pathlib import Path
import shutil,hashlib,sys,json
root=Path(__file__).resolve().parents[1];dest=root/'runs'/('dsk-8k-source-'+sys.argv[1]);dest.mkdir()
files=['cfp/runtime/dsk_ordered_bank.py','cfp/analysis.py','cfp/dsk_projected_analysis.py','cfp/dsk_hca_planner.py','scripts/dsk_joint_projected_profile.py','scripts/dsk_joint_phases.py','scripts/dsk_hca_profile_domain.py','scripts/prepare_dsk_8k.py','scripts/check_dsk_8k.sbatch','scripts/snapshot_dsk_8k.py','cfp/dsk_joint_projected_planner.py','scripts/check_dsk_joint_lm.py','scripts/check_dsk_joint_lm.sbatch','scripts/snapshot_dsk_joint_lm.py','scripts/dsk_lm_plans.py','cfp/runtime/dsk_projected_replicated.py','scripts/dsk_pipeline_step.py','scripts/train_dsk_research.py','scripts/train_dsk_research.sbatch','scripts/snapshot_dsk_train.py','cfp/runtime/dsk_projected.py','cfp/runtime/dsk_projected_hca.py','scripts/dsk_pipeline_inputs.py','scripts/snapshot_dsk_mixed_pipeline.py','scripts/check_dsk_mixed_pipeline_8.sbatch','cfp/configuration.py','cfp/runtime/transport.py','cfp/runtime/executor.py','cfp/runtime/dsk_lm.py','cfp/runtime/dsk_pipeline.py',
 'scripts/check_dsk_pipeline.py','scripts/dsk_pipeline_training.py','scripts/dsk_pipeline_diagnostic.py','scripts/check_dsk_pipeline_8.sbatch','scripts/check_dsk_pipeline.sbatch','scripts/snapshot_dsk_pipeline.py','scripts/bench_dsk_local.py','scripts/check_dsk_lm.py','workloads/dsk/load.py']
files += [str(p.relative_to(root)) for p in (root/'models').glob('dsk_*.py')]
for f in files:
 p=dest/f;p.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(root/f,p)
for d in ['models','cfp','cfp/runtime','scripts','workloads','workloads/dsk']:(dest/d/'__init__.py').touch()
vendor=dest/'vendor'/'dsk';vendor.mkdir(parents=True)
for name in ['deepseek_torch.py','deepseek_layer_spec.py','deepseek_grouped_mlp.py','SOURCE.json','README.txt']:shutil.copy2(root/'vendor'/'dsk'/name,vendor/name)
plans=dest/'layer_plans';plans.mkdir()
for name in ['plan.json','hca-plan.json']:
 shutil.copy2(root/'runs/dsk-joint-lm-plan-preparation'/name,plans/name)
manifest={str(p.relative_to(dest)):hashlib.sha256(p.read_bytes()).hexdigest() for p in dest.rglob('*') if p.is_file()}
(dest/'manifest.json').write_text(json.dumps(manifest,indent=2));print(dest)

