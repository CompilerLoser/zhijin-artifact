#!/bin/bash
#SBATCH --job-name=cfp-comm-diag
#SBATCH --partition=YOUR_CLUSTER_SETTING
#SBATCH --qos=YOUR_CLUSTER_SETTING
#SBATCH --nodes=2
#SBATCH --ntasks=2
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=8
#SBATCH --time=00:05:00
#SBATCH --output=/opt/cfp-workspace/logs/dsk-comm-diag-%j.log
set -uo pipefail
source /opt/cfp-workspace/env/activate_autoparallel.sh
cd /opt/cfp-workspace/src/cfp_next/experment
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1
export TMPDIR=/opt/cfp-workspace/tmp/cfp-next-inputs-20261210
export DIAG_ROOT="$PWD/runs/dsk-comm-diag-$SLURM_JOB_ID"
mkdir -p "$DIAG_ROOT"
scontrol show hostnames "$SLURM_JOB_NODELIST" > "$DIAG_ROOT/nodes.txt"
export MASTER_ADDR=$(head -1 "$DIAG_ROOT/nodes.txt")
export MASTER_PORT=$((20000+SLURM_JOB_ID%20000))
export NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT,NET,ENV
for mode in default socket; do
 export DIAG_MODE=$mode DIAG_OUT="$DIAG_ROOT/$mode"
 mkdir -p "$DIAG_OUT"
 export NCCL_DEBUG_FILE="$DIAG_OUT/nccl.%h.%p.log"
 if [ "$mode" = socket ]; then export NCCL_IB_DISABLE=1; fi
 timeout --signal=TERM --kill-after=10s 100s srun --kill-on-bad-exit=1 bash -c 'python -m torch.distributed.run --nnodes=2 --nproc_per_node=4 --node_rank=$SLURM_PROCID --master_addr=$MASTER_ADDR --master_port=$MASTER_PORT "$DIAG_SCRIPT"' > "$DIAG_OUT/process.log" 2>&1
 rc=$?
 echo "$mode exit=$rc" | tee -a "$DIAG_ROOT/exits.txt"
 # srun has returned; verify no live owned step before launching another transport.
 squeue --steps -j "$SLURM_JOB_ID" -h -o "%i %T" > "$DIAG_OUT/steps-after.txt"
 if grep -v '\.batch\|\.extern' "$DIAG_OUT/steps-after.txt" | grep -q .; then
  echo "Owned step remains; stop diagnostic sequence" >> "$DIAG_ROOT/exits.txt"
  exit 1
 fi
 export MASTER_PORT=$((MASTER_PORT+1))
done
