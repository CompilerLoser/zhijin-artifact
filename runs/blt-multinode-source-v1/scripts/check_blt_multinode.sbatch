#!/bin/bash
#SBATCH --partition=YOUR_CLUSTER_SETTING
#SBATCH --qos=YOUR_CLUSTER_SETTING
#SBATCH --nodes=2
#SBATCH --ntasks=2
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=32
#SBATCH --time=00:10:00
#SBATCH --output=/opt/cfp-workspace/logs/cfp-next-baselines-20261210/blt-multinode-%j.log
set -eo pipefail
source /opt/cfp-workspace/env/activate_autoparallel.sh
cd /opt/cfp-workspace/src/cfp_next/experment
export BLT_SNAPSHOT="$PWD/runs/blt-multinode-source-v1"
export PYTHONPATH="$BLT_SNAPSHOT/scripts:$BLT_SNAPSHOT:$PWD" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 TORCHINDUCTOR_COMPILE_THREADS=1
export BLT_COMPILE_CACHE=/opt/cfp-workspace/cache/cfp-next-baselines-20261210-blt-research-local-compile-1785495
export TMPDIR=/opt/cfp-workspace/tmp/cfp-next-baselines-20261210-blt-multinode-$SLURM_JOB_ID
mkdir -p "$TMPDIR"
export TMP=$TMPDIR TEMP=$TMPDIR XDG_CACHE_HOME=$TMPDIR/xdg
export BLT_MASTER=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -1)
export BLT_PORT=$((20000+SLURM_JOB_ID%20000))
# Whole job time-limited; each stage is a fresh process group. No Socket/IB override.
for BLT_STAGE in validate profile train; do
 export BLT_STAGE
 timeout --signal=TERM --kill-after=10s 500s srun --kill-on-bad-exit=1 bash -c 'hostname; python -m torch.distributed.run --nnodes=2 --nproc_per_node=4 --node_rank=$SLURM_PROCID --master_addr=$BLT_MASTER --master_port=$BLT_PORT "$BLT_SNAPSHOT/scripts/blt_multinode_stage.py" "$BLT_STAGE"'
 export BLT_PORT=$((BLT_PORT+1))
done
