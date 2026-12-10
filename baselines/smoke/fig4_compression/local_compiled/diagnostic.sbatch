#!/bin/bash
#SBATCH --partition=YOUR_CLUSTER_SETTING
#SBATCH --qos=YOUR_CLUSTER_SETTING
#SBATCH --nodes=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=32
#SBATCH --time=00:08:00
#SBATCH --job-name=cfp-next-baselines-fig4
set -e
R=/opt/cfp-workspace
source "$R/env/activate_autoparallel.sh"
SNAP=$1
BASE=$R/runs/cfp-next-baselines-20261210/fig4-local-compiled-$SLURM_JOB_ID
CACHE=$R/cache/cfp-next-baselines-20261210/fig4-local-compiled-1785068
mkdir -p "$BASE" "$CACHE/tmp"
export TMPDIR=$CACHE/tmp TMP=$CACHE/tmp TEMP=$CACHE/tmp XDG_CACHE_HOME=$CACHE/xdg PYTHONDONTWRITEBYTECODE=1
export TORCHINDUCTOR_CACHE_DIR=$CACHE/inductor TRITON_CACHE_DIR=$CACHE/triton CUDA_CACHE_PATH=$CACHE/cuda TORCH_EXTENSIONS_DIR=$CACHE/extensions
export TORCHINDUCTOR_COMPILE_THREADS=1
cd "$BASE"
nvidia-smi topo -m > topology.txt
python -m torch.distributed.run --standalone --nproc-per-node=4 "$SNAP/diagnostic.py"
