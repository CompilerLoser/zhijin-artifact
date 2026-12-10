#!/bin/bash
#SBATCH --partition=YOUR_CLUSTER_SETTING
#SBATCH --qos=YOUR_CLUSTER_SETTING
#SBATCH --nodes=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=32
#SBATCH --time=00:20:00
#SBATCH --job-name=cfp-next-baselines-wide
set -e
R=/opt/cfp-workspace
source "$R/env/activate_autoparallel.sh"
SNAP=$1
BASE=$R/cache/cfp-next-baselines-20261210/package8-wide-$SLURM_JOB_ID
CACHE=$R/cache/cfp-next-baselines-20261210/compiled-1784847
mkdir -p "$BASE/tmp"
export TMPDIR=$BASE/tmp TMP=$BASE/tmp TEMP=$BASE/tmp XDG_CACHE_HOME=$BASE/xdg
export TORCH_EXTENSIONS_DIR=$CACHE/extensions TORCHINDUCTOR_CACHE_DIR=$CACHE/inductor TRITON_CACHE_DIR=$CACHE/triton CUDA_CACHE_PATH=$CACHE/cuda
export TORCHINDUCTOR_COMPILE_THREADS=1 PYTHONDONTWRITEBYTECODE=1 FIXED_BW=6.580394667424912
cd "$BASE"
timeout 1140 python -m torch.distributed.run --standalone --nproc-per-node=4 "$SNAP/ap_wide.py"
