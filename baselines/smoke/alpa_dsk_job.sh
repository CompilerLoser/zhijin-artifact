#!/bin/bash
#SBATCH --partition=YOUR_CLUSTER_SETTING
#SBATCH --qos=YOUR_CLUSTER_SETTING
#SBATCH --nodes=1
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=8
#SBATCH --time=00:10:00
#SBATCH --job-name=cfp-next-baselines-dsk
set -e
ROOT=/opt/cfp-workspace
source "$ROOT/env/activate_alpa.sh"
BASE=$ROOT/cache/cfp-next-baselines-20261210/alpa-dsk-${SLURM_JOB_ID}
mkdir -p "$BASE/tmp"
export TMPDIR=$BASE/tmp TMP=$BASE/tmp TEMP=$BASE/tmp XDG_CACHE_HOME=$BASE/xdg
export TORCH_EXTENSIONS_DIR=$BASE/extensions TORCHINDUCTOR_CACHE_DIR=$BASE/inductor TRITON_CACHE_DIR=$BASE/triton CUDA_CACHE_PATH=$BASE/cuda
export PYTHONDONTWRITEBYTECODE=1
export JAX_COMPILATION_CACHE_DIR=$BASE/jax CUPY_CACHE_DIR=$BASE/cupy RAY_TMPDIR=$BASE/ray
cd "$BASE"
timeout 480 python "$ROOT/src/cfp_next/experment/baselines/smoke/dsk_alpa.py"
