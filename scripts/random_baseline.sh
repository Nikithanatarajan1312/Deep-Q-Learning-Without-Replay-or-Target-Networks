#!/usr/bin/env bash
# Random-policy baseline: all 5 games x 5 seeds, 5M transitions each, run in parallel.
# Usage: bash scripts/random_baseline.sh [parallel_jobs]
set -euo pipefail
JOBS=${1:-5}
mkdir -p logs
for GAME in asterix breakout freeway seaquest space_invaders; do
  for SEED in 0 1 2 3 4; do
    echo "$GAME $SEED"
  done
done | xargs -P "$JOBS" -L 1 bash -c '
  python -m src.train --agent random --game "$0" --seed "$1" \
    > logs/random_$0_seed$1.log 2>&1 && echo "done $0 seed=$1" || echo "FAILED $0 seed=$1"'
