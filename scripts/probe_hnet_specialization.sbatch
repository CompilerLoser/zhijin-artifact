#!/bin/bash
#SBATCH --partition=YOUR_CLUSTER_SETTING
#SBATCH --qos=YOUR_CLUSTER_SETTING
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --time=00:08:00
#SBATCH --output=/opt/cfp-workspace/logs/cfp-next-inputs-20261210/hnet-specialization-%j.log
set -euo pipefail
source /opt/cfp-workspace/env/activate_autoparallel.sh
cd /opt/cfp-workspace/src/cfp_next/experment
export PYTHONPATH="$CFP_HNET_SNAPSHOT:$PWD" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1
export TMPDIR=/opt/cfp-workspace/tmp/cfp-next-inputs-20261210
# CFP_HNET_TRITON_CACHE is supplied only after artifact copy/path verification.
: "${CFP_HNET_TRITON_CACHE:?private warm cache root required}"
export TRITON_F32_DEFAULT=ieee
export RANK=0
python "$CFP_HNET_SNAPSHOT/scripts/probe_hnet_specialization.py"
