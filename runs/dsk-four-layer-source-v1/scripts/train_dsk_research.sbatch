#!/bin/bash
#SBATCH --job-name=cfp-dsk-train
#SBATCH --partition=YOUR_CLUSTER_SETTING
#SBATCH --qos=YOUR_CLUSTER_SETTING
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=16
#SBATCH --time=00:03:00
#SBATCH --output=/opt/cfp-workspace/logs/dsk-train-%j.log
set -eo pipefail
source /opt/cfp-workspace/env/activate_autoparallel.sh
cd /opt/cfp-workspace/src/cfp_next/experment
export PYTHONPATH="$DSK_SNAPSHOT:$PWD" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1
export TMPDIR=/opt/cfp-workspace/tmp/cfp-next-inputs-20261210
output="$PWD/runs/dsk-train-$SLURM_JOB_ID"
# Separate completed processes: no oracle/model retained across modes.
CUDA_VISIBLE_DEVICES=0 python "$DSK_SNAPSHOT/scripts/train_dsk_research.py" --mode serial --output "$output/serial"
modes=$(python -c 'import json,os;from pathlib import Path;p=Path(os.environ["DSK_SNAPSHOT"])/"layer_plans";r=[json.load(open(p/n)) for n in ["plan.json","hca-plan.json"]];print("full" if all(x["full"]["selected"]==x["flat_only"]["selected"] for x in r) else "full flat_only")')
for mode in $modes; do
 python -m torch.distributed.run --standalone --nproc_per_node=4 "$DSK_SNAPSHOT/scripts/train_dsk_research.py" --mode "$mode" --output "$output/$mode"
done
