#!/bin/bash
#SBATCH --partition=YOUR_CLUSTER_SETTING
#SBATCH --qos=YOUR_CLUSTER_SETTING
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=16
#SBATCH --time=00:08:00
#SBATCH --output=/opt/cfp-workspace/logs/cfp-next-baselines-20261210/hnet-latent-sharded-%j.log
set -euo pipefail
source /opt/cfp-workspace/env/activate_autoparallel.sh
cd /opt/cfp-workspace/src/cfp_next/experment
export HNET_LATENT_SOURCE="$PWD/runs/hnet-latent-sharded-source-v1"
export PYTHONPATH="$HNET_LATENT_SOURCE:$PWD" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1
export TMPDIR=/opt/cfp-workspace/tmp/cfp-next-baselines-20261210-hnet-latent-sharded-$SLURM_JOB_ID
mkdir -p "$TMPDIR"
export TMP=$TMPDIR TEMP=$TMPDIR XDG_CACHE_HOME=$TMPDIR/xdg
python -m torch.distributed.run --standalone --nproc_per_node=4 "$HNET_LATENT_SOURCE/scripts/check_hnet_latent_sharded.py"
