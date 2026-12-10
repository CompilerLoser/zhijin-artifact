#!/bin/bash
#SBATCH --partition=YOUR_CLUSTER_SETTING
#SBATCH --qos=YOUR_CLUSTER_SETTING
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --time=00:15:00
#SBATCH --job-name=cfp-next-baselines-single
set -e
R=/opt/cfp-workspace
source "$R/env/activate_autoparallel.sh"
SNAP=$(dirname "$(readlink -f "$0")")
# Slurm spool path is not the source snapshot: caller passes the frozen source path.
SNAP=$1
BASE=$R/cache/cfp-next-baselines-20261210/package8-single-$SLURM_JOB_ID
mkdir -p "$BASE/tmp"
export TMPDIR=$BASE/tmp TMP=$BASE/tmp TEMP=$BASE/tmp XDG_CACHE_HOME=$BASE/xdg
export TORCH_EXTENSIONS_DIR=$BASE/extensions TORCHINDUCTOR_CACHE_DIR=$BASE/inductor TRITON_CACHE_DIR=$BASE/triton CUDA_CACHE_PATH=$BASE/cuda
export TORCHINDUCTOR_COMPILE_THREADS=2 PYTHONDONTWRITEBYTECODE=1
cd "$BASE"
timeout 840 python "$SNAP/direct_compiled.py"
