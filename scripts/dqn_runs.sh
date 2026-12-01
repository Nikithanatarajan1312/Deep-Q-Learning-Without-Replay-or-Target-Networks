#!/usr/bin/env bash
# DQN baseline: given games x 5 seeds, 5M transitions each, run in parallel (slow: run overnight).
# Usage: bash scripts/dqn_runs.sh "<games>" [parallel_jobs]
#   e.g. bash scripts/dqn_runs.sh "breakout asterix" 10
set -euo pipefail
GAMES=${1:?"usage: dqn_runs.sh \"<games>\" [jobs]"}
JOBS=${2:-5}
mkdir -p logs
for GAME in $GAMES; do
  for SEED in 0 1 2 3 4; do
    echo "$GAME $SEED"
  done
done | xargs -P "$JOBS" -L 1 bash -c '
  python -m src.train --agent dqn --game "$0" --seed "$1" \
    > logs/dqn_$0_seed$1.log 2>&1 && echo "done $0 seed=$1" || echo "FAILED $0 seed=$1"'
