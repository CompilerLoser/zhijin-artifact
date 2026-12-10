#!/bin/bash
#SBATCH --partition=YOUR_CLUSTER_SETTING
#SBATCH --qos=YOUR_CLUSTER_SETTING
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=16
#SBATCH --time=00:08:00
#SBATCH --output=/opt/cfp-workspace/logs/dsk-pipeline-%j.log
set -euo pipefail
source /opt/cfp-workspace/env/activate_autoparallel.sh
cd /opt/cfp-workspace/src/cfp_next/experment
export PYTHONPATH="$DSK_SNAPSHOT:$PWD" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 TORCHINDUCTOR_COMPILE_THREADS=1
export TMPDIR=/opt/cfp-workspace/tmp/cfp-next-inputs-20261210
if [ -n "${DSK_CACHE_SEED:-}" ]; then
  cache_target="/opt/cfp-workspace/cache/cfp-next-inputs-20261210/dsk-${SLURM_JOB_ID}"
  cp -a "$DSK_CACHE_SEED" "$cache_target"
fi
python -m torch.distributed.run --standalone --nproc_per_node=4 "$DSK_SNAPSHOT/scripts/check_dsk_pipeline.py"

