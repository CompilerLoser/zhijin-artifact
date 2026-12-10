#!/bin/bash
#SBATCH --partition=YOUR_CLUSTER_SETTING
#SBATCH --qos=YOUR_CLUSTER_SETTING
#SBATCH --nodes=1
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=8
#SBATCH --time=00:20:00
#SBATCH --job-name=cfp-next-baselines-dsk
set -e
ROOT=/opt/cfp-workspace
source "$ROOT/env/activate_autoparallel.sh"
BASE=$ROOT/cache/cfp-next-baselines-20261210/compiled-${SLURM_JOB_ID}
mkdir -p "$BASE/tmp"
export TMPDIR=$BASE/tmp TMP=$BASE/tmp TEMP=$BASE/tmp XDG_CACHE_HOME=$BASE/xdg
export TORCH_EXTENSIONS_DIR=${CACHE_BASE:-$BASE}/extensions TORCHINDUCTOR_CACHE_DIR=${CACHE_BASE:-$BASE}/inductor TRITON_CACHE_DIR=${CACHE_BASE:-$BASE}/triton CUDA_CACHE_PATH=${CACHE_BASE:-$BASE}/cuda
export PYTHONDONTWRITEBYTECODE=1
cd "$BASE"
timeout 1140 python -m torch.distributed.run --standalone --nproc-per-node=${NPROC:-2} "$ROOT/src/cfp_next/experment/baselines/smoke/compiled_step.py"
