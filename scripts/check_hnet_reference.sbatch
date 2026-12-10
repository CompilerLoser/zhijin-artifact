#!/bin/bash
#SBATCH --job-name=cfp-hnet-reference
#SBATCH --partition=YOUR_CLUSTER_SETTING
#SBATCH --qos=YOUR_CLUSTER_SETTING
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --time=00:05:00
#SBATCH --output=/opt/cfp-workspace/logs/cfp-next-inputs-20261210/hnet-reference-%j.log
set -euo pipefail
source /opt/cfp-workspace/env/activate_autoparallel.sh
cd /opt/cfp-workspace/src/cfp_next/experment
export PYTHONPATH="$PWD" OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python scripts/check_hnet_reference.py --device cuda --out "runs/hnet-reference-${SLURM_JOB_ID}/result.json"
