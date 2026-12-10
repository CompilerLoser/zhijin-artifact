#!/bin/bash
#SBATCH --job-name=cfp-dsk-8k
#SBATCH --partition=YOUR_CLUSTER_SETTING
#SBATCH --qos=YOUR_CLUSTER_SETTING
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=16
#SBATCH --time=00:10:00
#SBATCH --output=/opt/cfp-workspace/logs/dsk-8k-%j.log
set -eo pipefail
source /opt/cfp-workspace/env/activate_autoparallel.sh
cd /opt/cfp-workspace/src/cfp_next/experment
export PYTHONPATH="$DSK_SNAPSHOT:$PWD" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1
export TMPDIR=/opt/cfp-workspace/tmp/cfp-next-inputs-20261210
python -m torch.distributed.run --standalone --nproc_per_node=4 "$DSK_SNAPSHOT/scripts/prepare_dsk_8k.py"
python -m torch.distributed.run --standalone --nproc_per_node=4 "$DSK_SNAPSHOT/scripts/train_dsk_research.py" --mode full --csa-plan "$PWD/runs/dsk-8k-$SLURM_JOB_ID/joint-plan.json" --hca-plan "$PWD/runs/dsk-8k-$SLURM_JOB_ID/hca-plan.json" --max-tokens 8192 --settings measurement_default8192 --warmup 1 --window-steps 1 --output "$PWD/runs/dsk-8k-$SLURM_JOB_ID/training"
