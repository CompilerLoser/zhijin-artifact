#!/bin/bash
#SBATCH --job-name=cfp-blt-bucket-compile
#SBATCH --partition=YOUR_CLUSTER_SETTING
#SBATCH --qos=YOUR_CLUSTER_SETTING
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=16
#SBATCH --time=00:15:00
#SBATCH --output=/opt/cfp-workspace/logs/cfp-next-inputs-20261210/blt-bucket-compile-%j.log
set -euo pipefail
source /opt/cfp-workspace/env/activate_autoparallel.sh
cd /opt/cfp-workspace/src/cfp_next/experment
export PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 TORCHINDUCTOR_COMPILE_THREADS=1
export TMPDIR=/opt/cfp-workspace/tmp/cfp-next-inputs-20261210
mkdir -p "$TMPDIR"
python -m torch.distributed.run --standalone --nproc_per_node=4 scripts/check_blt_bucket_compile.py
