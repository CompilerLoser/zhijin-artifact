#!/bin/bash
#SBATCH --partition=YOUR_CLUSTER_SETTING
#SBATCH --qos=YOUR_CLUSTER_SETTING
#SBATCH --nodes=1
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=8
#SBATCH --time=00:05:00
#SBATCH --job-name=cfp-next-baselines-cp
set -e
R=/opt/cfp-workspace
source "$R/env/activate_megatron.sh"
SNAP=$1
BASE=$R/runs/cfp-next-baselines-20261210/megatron-cp-$SLURM_JOB_ID
CACHE=$R/cache/cfp-next-baselines-20261210/megatron-cp-$SLURM_JOB_ID
mkdir -p "$BASE" "$CACHE/tmp"
export TMPDIR=$CACHE/tmp TMP=$CACHE/tmp TEMP=$CACHE/tmp XDG_CACHE_HOME=$CACHE/xdg PYTHONDONTWRITEBYTECODE=1
export TORCHINDUCTOR_CACHE_DIR=$CACHE/inductor TRITON_CACHE_DIR=$CACHE/triton CUDA_CACHE_PATH=$CACHE/cuda TORCH_EXTENSIONS_DIR=$CACHE/extensions
export NVTE_DEBUG=1 NVTE_DEBUG_LEVEL=2
cd "$BASE"
python -m torch.distributed.run --standalone --nproc-per-node=2 "$SNAP/te_packed.py"
