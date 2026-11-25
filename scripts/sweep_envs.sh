#!/usr/bin/env bash
# PQN environment sweep, run in parallel.
# Usage: bash scripts/sweep_envs.sh <game> <controlled|native> [parallel_jobs]
#   e.g. bash scripts/sweep_envs.sh breakout controlled 8
# Each job uses 1 torch thread, so set parallel_jobs to about (CPU cores - 2).
# Logs go to logs/<game>_<batching>_N<n>_seed<s>.log
set -euo pipefail
GAME=${1:-breakout}
BATCHING=${2:-controlled}
JOBS=${3:-8}
mkdir -p logs
for N in 128 32 8 2 1; do
  for SEED in 0 1 2 3 4; do
    echo "$N $SEED"
  done
done | xargs -P "$JOBS" -L 1 bash -c '
  python -m src.train --agent pqn --game '"$GAME"' --num-envs "$0" --batching '"$BATCHING"' --seed "$1" \
    > logs/'"$GAME"'_'"$BATCHING"'_N$0_seed$1.log 2>&1 && echo "done N=$0 seed=$1" || echo "FAILED N=$0 seed=$1"'
