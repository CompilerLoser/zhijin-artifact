#!/bin/bash
#SBATCH --partition=YOUR_CLUSTER_SETTING
#SBATCH --qos=YOUR_CLUSTER_SETTING
#SBATCH --nodes=1
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=8
#SBATCH --time=00:10:00
#SBATCH --job-name=cfp-next-baselines
ROOT=/opt/cfp-workspace
WORK=$ROOT/src/cfp_next/experment/baselines/smoke
OUT=$ROOT/logs/cfp-next-baselines-20261210
for kind in alpa autoparallel megatron; do
(
source "$ROOT/env/activate_$kind.sh" || exit 1
BASE=$ROOT/cache/cfp-next-baselines-20261210/$kind
mkdir -p "$BASE/tmp"
export TMPDIR=$BASE/tmp TMP=$BASE/tmp TEMP=$BASE/tmp
export XDG_CACHE_HOME=$BASE/xdg TORCH_HOME=$BASE/torch HF_HOME=$BASE/hf
export TORCH_EXTENSIONS_DIR=$BASE/extensions TORCHINDUCTOR_CACHE_DIR=$BASE/inductor TRITON_CACHE_DIR=$BASE/triton CUDA_CACHE_PATH=$BASE/cuda CUPY_CACHE_DIR=$BASE/cupy JAX_COMPILATION_CACHE_DIR=$BASE/jax NUMBA_CACHE_DIR=$BASE/numba MPLCONFIGDIR=$BASE/mpl RAY_TMPDIR=$BASE/ray
export PYTHONDONTWRITEBYTECODE=1
cd "$BASE"
if [ "$kind" = alpa ]; then
timeout 150 python "$WORK/check.py" "$kind"
else
timeout 150 python -m torch.distributed.run --standalone --nproc-per-node=2 "$WORK/check.py" "$kind"
fi
) > "$OUT/$kind.log" 2>&1
echo "$kind exit=$?"
done
