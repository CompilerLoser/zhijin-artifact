#!/bin/bash
#SBATCH --job-name=cfp-dsk-m0
#SBATCH --partition=YOUR_CLUSTER_SETTING
#SBATCH --qos=YOUR_CLUSTER_SETTING
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=8
#SBATCH --time=00:12:00
#SBATCH --output=/opt/cfp-workspace/logs/cfp-dsk-%j.log
set -eo pipefail
source /opt/cfp-workspace/env/activate_autoparallel.sh
cd /opt/cfp-workspace/src/cfp_next/experment
export PYTHONPATH="$PWD" OMP_NUM_THREADS=1
hostname
nvidia-smi topo -m
nvidia-smi --query-gpu=name,memory.total --format=csv
export CFP_HNET_EMA_KERNEL=official CFP_AUTO_HNET=1
python -m torch.distributed.run --standalone --nproc_per_node=4 scripts/check_hnet_distributed.py
export CFP_HNET_PLAN_DIR="hnet-core-${SLURM_JOB_ID}"
python -m torch.distributed.run --standalone --nproc_per_node=4 scripts/bench_hnet_core.py
