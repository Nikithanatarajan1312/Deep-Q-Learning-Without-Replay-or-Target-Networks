#!/usr/bin/env bash
# PQN environment sweep: N in {1, 2, 8, 32, 128} x 5 seeds, for each game and batching condition.
# Slowest runs (N=1) are queued first so parallel jobs stay busy until the end.
# Usage: bash scripts/sweep_envs.sh "<games>" "<conditions>" [parallel_jobs]
#   e.g. bash scripts/sweep_envs.sh "breakout asterix" "controlled native" 8
# Existing runs are skipped (train.py refuses to overwrite), so the script can be re-run safely.
set -uo pipefail
GAMES=${1:-breakout}
CONDITIONS=${2:-controlled}
JOBS=${3:-8}
mkdir -p logs
for N in 1 2 8 32 128; do
  for GAME in $GAMES; do
    for BATCHING in $CONDITIONS; do
      for SEED in 0 1 2 3 4; do
        echo "$GAME $BATCHING $N $SEED"
      done
    done
  done
done | xargs -P "$JOBS" -L 1 bash -c '
  python -m src.train --agent pqn --game "$0" --batching "$1" --num-envs "$2" --seed "$3" \
    > "logs/pqn_$0_$1_N$2_seed$3.log" 2>&1 && echo "done $0 $1 N=$2 seed=$3" || echo "FAILED $0 $1 N=$2 seed=$3"'
