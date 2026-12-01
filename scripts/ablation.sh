#!/usr/bin/env bash
# PQN ablation: streaming components added to PQN at low N, 5 seeds each, run in parallel.
# Usage: bash scripts/ablation.sh "<game>" "<Ns>" "<arms>" [parallel_jobs]
#   arms are flag sets; use '+' to combine flags in one arm, e.g. "watkins sparse traces watkins+sparse"
#   e.g. bash scripts/ablation.sh breakout "1 2" "watkins sparse" 10
# Slow arms (traces, obgd) are queued first so they start immediately.
set -euo pipefail
GAME=$1; NS=$2; ARMS=$3; JOBS=${4:-8}
mkdir -p logs
flag() { case $1 in
  watkins) echo "--returns watkins";; traces) echo "--traces";; sparse) echo "--sparse-init";;
  obgd) echo "--obgd";; norm) echo "--normalize";; *) echo "unknown arm $1" >&2; exit 1;; esac; }
{
  for ARM in $ARMS; do
    FLAGS=""; for a in ${ARM//+/ }; do FLAGS="$FLAGS $(flag "$a")"; done
    SLOW=0; [[ $ARM == *traces* || $ARM == *obgd* ]] && SLOW=1
    for N in $NS; do for SEED in 0 1 2 3 4; do
      echo "$SLOW $N $SEED $ARM $FLAGS"
    done; done
  done
} | sort -r -s -k1,1 | cut -d' ' -f2- | xargs -P "$JOBS" -L 1 bash -c '
  N=$0; SEED=$1; ARM=$2; shift 2
  python -m src.train --agent pqn --game '"$GAME"' --num-envs "$N" --batching controlled --seed "$SEED" "$@" \
    > logs/ablation_'"$GAME"'_${ARM}_N${N}_seed${SEED}.log 2>&1 && echo "done $ARM N=$N seed=$SEED" || echo "FAILED $ARM N=$N seed=$SEED"'
