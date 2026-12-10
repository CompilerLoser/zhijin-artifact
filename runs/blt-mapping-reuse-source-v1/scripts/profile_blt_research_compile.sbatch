#!/bin/bash
#SBATCH --partition=YOUR_CLUSTER_SETTING
#SBATCH --qos=YOUR_CLUSTER_SETTING
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=32
#SBATCH --time=00:08:00
#SBATCH --output=/opt/cfp-workspace/logs/cfp-next-baselines-20261210/blt-batch-profile-%j.log
set -euo pipefail
source /opt/cfp-workspace/env/activate_autoparallel.sh
cd /opt/cfp-workspace/src/cfp_next/experment
export BLT_SNAPSHOT="$PWD/runs/blt-research-local-compile-profile-source-v1"
export BLT_PROFILE_SOURCE="$PWD/runs/blt-research-local-compile-profile-source-v1"
export TORCHINDUCTOR_COMPILE_THREADS=1
export BLT_COMPILE_CACHE=/opt/cfp-workspace/cache/cfp-next-baselines-20261210-blt-research-local-compile-1785495
export PYTHONPATH="$BLT_SNAPSHOT:$PWD" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1
export TMPDIR=/opt/cfp-workspace/tmp/cfp-next-baselines-20261210-blt-batch-profile-$SLURM_JOB_ID
mkdir -p "$TMPDIR"
export TMP=$TMPDIR TEMP=$TMPDIR XDG_CACHE_HOME=$TMPDIR/xdg
python -m torch.distributed.run --standalone --nproc_per_node=4 "$BLT_PROFILE_SOURCE/scripts/profile_blt_research.py" --compile-local
read -ra choices <<< "$(python -c 'import json,sys;print(" ".join(json.load(open(sys.argv[1]))))' "runs/blt-batch-profile-$SLURM_JOB_ID/recheck_ids.json")"
python -m torch.distributed.run --standalone --nproc_per_node=4 "$BLT_PROFILE_SOURCE/scripts/train_blt_research.py" --candidate-ids "${choices[@]}" --profile "runs/blt-batch-profile-$SLURM_JOB_ID/request.json" --plans "runs/blt-batch-profile-$SLURM_JOB_ID/plans" --packs 'workloads/blt/manual_profile_holdout.json#new_measurement_1' 'workloads/blt/manual_profile_holdout.json#new_measurement_2' --warmup 2 --windows 3 --output "runs/blt-batch-profile-$SLURM_JOB_ID/recheck"
