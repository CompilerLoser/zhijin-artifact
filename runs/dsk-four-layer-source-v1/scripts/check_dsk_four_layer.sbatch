#!/bin/bash
#SBATCH --job-name=cfp-dsk-four-layer
#SBATCH --partition=YOUR_CLUSTER_SETTING
#SBATCH --qos=YOUR_CLUSTER_SETTING
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=16
#SBATCH --time=00:08:00
#SBATCH --output=/opt/cfp-workspace/logs/dsk-four-layer-%j.log
set -eo pipefail
source /opt/cfp-workspace/env/activate_autoparallel.sh
cd /opt/cfp-workspace/src/cfp_next/experment
export PYTHONPATH="$DSK_SNAPSHOT:$PWD" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1
export TMPDIR=/opt/cfp-workspace/tmp/cfp-next-inputs-20261210
python -m torch.distributed.run --standalone --nproc_per_node=4 "$DSK_SNAPSHOT/scripts/check_dsk_four_layer.py"
python -m torch.distributed.run --standalone --nproc_per_node=4 "$DSK_SNAPSHOT/scripts/train_dsk_research.py" --mode full --csa-plan "$DSK_SNAPSHOT/layer_plans/plan.json" --hca-plan "$DSK_SNAPSHOT/layer_plans/hca-plan.json" --ratios 4 128 4 128 --settings measurement_default4096 --warmup 1 --window-steps 1 --output "$PWD/runs/dsk-four-layer-$SLURM_JOB_ID/training"
