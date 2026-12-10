#!/bin/bash
#SBATCH --job-name=cfp-hnet-lm
#SBATCH --partition=YOUR_CLUSTER_SETTING
#SBATCH --qos=YOUR_CLUSTER_SETTING
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=8
#SBATCH --time=00:15:00
#SBATCH --output=/opt/cfp-workspace/logs/cfp-hnet-%j.log
set -eo pipefail
source /opt/cfp-workspace/env/activate_autoparallel.sh
cd /opt/cfp-workspace/src/cfp_next/experment
export PYTHONPATH="$PWD" OMP_NUM_THREADS=1
hostname
nvidia-smi topo -m
nvidia-smi --query-gpu=name,memory.total --format=csv
python -m torch.distributed.run --standalone --nproc_per_node="${CFP_NPROC:-4}" "${CFP_ENTRY:-scripts/check_hnet_lm_multi.py}"
