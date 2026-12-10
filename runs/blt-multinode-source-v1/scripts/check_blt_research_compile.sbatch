#!/bin/bash
#SBATCH --partition=YOUR_CLUSTER_SETTING
#SBATCH --qos=YOUR_CLUSTER_SETTING
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=32
#SBATCH --time=00:12:00
#SBATCH --output=/opt/cfp-workspace/logs/cfp-next-baselines-20261210/blt-research-local-compile-%j.log
set -euo pipefail
source /opt/cfp-workspace/env/activate_autoparallel.sh
cd /opt/cfp-workspace/src/cfp_next/experment
export BLT_SNAPSHOT="$PWD/runs/blt-research-local-compile-source-v1"
export PYTHONPATH="$BLT_SNAPSHOT:$PWD" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 TORCHINDUCTOR_COMPILE_THREADS=1
export BLT_COMPILE_CACHE=/opt/cfp-workspace/cache/cfp-next-baselines-20261210-blt-research-local-compile-$SLURM_JOB_ID
export TMPDIR=/opt/cfp-workspace/tmp/cfp-next-baselines-20261210-blt-research-local-compile-$SLURM_JOB_ID
mkdir -p "$TMPDIR" "$BLT_COMPILE_CACHE"
export TMP=$TMPDIR TEMP=$TMPDIR XDG_CACHE_HOME=$TMPDIR/xdg
python -m torch.distributed.run --standalone --nproc_per_node=4 "$BLT_SNAPSHOT/scripts/check_blt_research_compile.py"
