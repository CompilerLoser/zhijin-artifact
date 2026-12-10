#!/bin/bash
#SBATCH --job-name=cfp-dsk-dp-pp
#SBATCH --partition=YOUR_CLUSTER_SETTING
#SBATCH --qos=YOUR_CLUSTER_SETTING
#SBATCH --nodes=2
#SBATCH --ntasks=2
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=16
#SBATCH --time=00:08:00
#SBATCH --output=/opt/cfp-workspace/logs/dsk-dp-pp-%j.log
set -eo pipefail
source /opt/cfp-workspace/env/activate_autoparallel.sh
cd /opt/cfp-workspace/src/cfp_next/experment
export PYTHONPATH="$DSK_SNAPSHOT:$PWD" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1
export TMPDIR=/opt/cfp-workspace/tmp/cfp-next-inputs-20261210
export CFP_MASTER=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -1)
export CFP_PORT=$((20000+SLURM_JOB_ID%20000))
timeout --signal=TERM --kill-after=10s 420s srun --kill-on-bad-exit=1 bash -c 'python -m torch.distributed.run --nnodes=2 --nproc_per_node=4 --node_rank=$SLURM_PROCID --master_addr=$CFP_MASTER --master_port=$CFP_PORT "$DSK_SNAPSHOT/scripts/check_dsk_dp_pp.py"'
