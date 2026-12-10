#!/bin/bash
#SBATCH --partition=YOUR_CLUSTER_SETTING
#SBATCH --qos=YOUR_CLUSTER_SETTING
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=16
#SBATCH --time=00:08:00
#SBATCH --output=/opt/cfp-workspace/logs/cfp-next-baselines-20261210/blt-complete-manual-%j.log
set -euo pipefail
source /opt/cfp-workspace/env/activate_autoparallel.sh
cd /opt/cfp-workspace/src/cfp_next/experment
export BLT_SNAPSHOT="$PWD/runs/blt-complete-manual-source-v2"
export PYTHONPATH="$BLT_SNAPSHOT:$PWD" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1
export TMPDIR=/opt/cfp-workspace/tmp/cfp-next-baselines-20261210-blt-complete-manual-$SLURM_JOB_ID
mkdir -p "$TMPDIR"
export TMP=$TMPDIR TEMP=$TMPDIR XDG_CACHE_HOME=$TMPDIR/xdg
python -m torch.distributed.run --standalone --nproc_per_node=4 "$BLT_SNAPSHOT/scripts/check_blt_complete_manual.py"
python -m torch.distributed.run --standalone --nproc_per_node=4 "$BLT_SNAPSHOT/scripts/train_blt_research.py" --profile "runs/blt-complete-manual-$SLURM_JOB_ID/request.json" --plans "runs/blt-complete-manual-$SLURM_JOB_ID/plans" --packs 'workloads/blt/manual_fixed4.json#measurement_2048' 'workloads/blt/manual_fixed4.json#measurement_4096' --warmup 1 --windows 3 --output "runs/blt-complete-manual-$SLURM_JOB_ID/training"
