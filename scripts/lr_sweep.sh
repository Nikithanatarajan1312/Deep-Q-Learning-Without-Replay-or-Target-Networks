#!/usr/bin/env bash
# PQN learning-rate sweep on Breakout, N=128, controlled batching, 5 seeds per LR.
# Usage: bash scripts/lr_sweep.sh [parallel_jobs]
# Runs go to results/pqn/breakout/lr<value>/seed<k>/; pick the best, then freeze it as DEFAULT_LR.
set -euo pipefail
JOBS=${1:-8}
mkdir -p logs
for LR in 1e-4 2.5e-4 5e-4; do
  for SEED in 0 1 2 3 4; do
    echo "$LR $SEED"
  done
done | xargs -P "$JOBS" -L 1 bash -c '
  python -m src.train --agent pqn --game breakout --num-envs 128 --batching controlled \
    --lr "$0" --seed "$1" --tag "lr$0" > logs/lr_sweep_lr$0_seed$1.log 2>&1 \
    && echo "done lr=$0 seed=$1" || echo "FAILED lr=$0 seed=$1"'
