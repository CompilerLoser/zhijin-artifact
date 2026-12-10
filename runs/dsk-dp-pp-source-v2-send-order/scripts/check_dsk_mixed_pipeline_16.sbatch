#!/bin/bash
#SBATCH --job-name=cfp-dsk-mixed-pp
#SBATCH --partition=YOUR_CLUSTER_SETTING
#SBATCH --qos=YOUR_CLUSTER_SETTING
#SBATCH --nodes=4
#SBATCH --ntasks=4
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=16
#SBATCH --time=00:08:00
#SBATCH --output=/opt/cfp-workspace/logs/dsk-mixed-pp16-%j.log
set -eo pipefail
source /opt/cfp-workspace/env/activate_autoparallel.sh
cd /opt/cfp-workspace/src/cfp_next/experment
export PYTHONPATH="$DSK_SNAPSHOT:$PWD" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1
export TMPDIR=/opt/cfp-workspace/tmp/cfp-next-inputs-20261210
export CFP_MASTER=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -1)
export CFP_PORT=$((20000 + SLURM_JOB_ID % 20000))
export DSK_RATIOS=4,128 DSK_BACKEND=projected DSK_COMPILE=0
export DSK_WARMUP=1 DSK_MEASURE_STEPS=3 DSK_WINDOW_STEPS=1
export DSK_LAYER_PLAN_DIR="$PWD/runs/dsk-mixed-pp16-$SLURM_JOB_ID/calibration"
export DSK_OUTPUT="$PWD/runs/dsk-mixed-pp16-$SLURM_JOB_ID/validation"
if [ "${DSK_ONLY_BENCH:-0}" != "1" ]; then
 export DSK_CALIBRATE_STAGE=1 DSK_VALIDATE_ONLY=1 DSK_BENCH_ONLY=0
 srun bash -c 'python -m torch.distributed.run --nnodes=4 --nproc_per_node=4 --node_rank=$SLURM_PROCID --master_addr=$CFP_MASTER --master_port=$CFP_PORT "$DSK_SNAPSHOT/scripts/check_dsk_pipeline.py"'
fi
export DSK_CALIBRATE_STAGE=0 DSK_VALIDATE_ONLY=0 DSK_BENCH_ONLY=1 DSK_TRAIN_SETTINGS=complete_640_1082
export DSK_OUTPUT="$PWD/runs/dsk-mixed-pp16-$SLURM_JOB_ID/training"
export CFP_PORT=$((CFP_PORT+1))
srun bash -c 'python -m torch.distributed.run --nnodes=4 --nproc_per_node=4 --node_rank=$SLURM_PROCID --master_addr=$CFP_MASTER --master_port=$CFP_PORT "$DSK_SNAPSHOT/scripts/check_dsk_pipeline.py"'

