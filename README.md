# Deep Q-Learning Without Replay Buffers or Target Networks

CSCE 642 (Fall 2026) course project: Nikitha Natarajan & Simantini Rembhotkar.

We compare **DQN**, **Streaming Q(λ)** (Elsayed et al., 2024) and **PQN** (Gallici et al., 2025) on MinAtar. We sweep PQN's number of parallel environments (128 → 1) under a controlled update budget, and test whether streaming components (ObGD, sparse init, eligibility traces, normalization) recover performance at low parallelism.

- Report source: [report/report.md](report/report.md). Build it with `bash report/build.sh` (needs pandoc + LaTeX).

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run

```bash
# random baseline (works now, which makes it a good smoke test)
python -m src.train --agent random --game breakout --total-transitions 20000 --seed 0

# PQN
python -m src.train --agent pqn --game breakout --num-envs 128 --batching controlled --seed 0
# PQN ablation arms (credit assignment)
python -m src.train --agent pqn --game breakout --num-envs 1 --returns watkins --seed 0   # forward view, Watkins cut
python -m src.train --agent pqn --game breakout --num-envs 1 --traces --seed 0           # backward-view traces

# DQN baseline
python -m src.train --agent dqn --game breakout --seed 0

# not implemented yet
python -m src.train --agent streamq --game breakout --seed 0
```

Component tests: `python -m tests.test_components`

Each run writes `results/<agent>/<game>/<tag>/seed<k>/{config.json, train.csv, eval.csv}`.
`train.csv` holds one summary row per 10k transitions (~20 KB per run), so `results/` is committed and both of us can plot every game.

Parallel PQN sweep: `bash scripts/sweep_envs.sh "breakout asterix" "controlled native" 8` (8 jobs at once; logs go to `logs/`).
Random baseline, all games × 5 seeds: `bash scripts/random_baseline.sh 5`.
DQN, given games × 5 seeds (slow, run overnight): `bash scripts/dqn_runs.sh "breakout asterix" 10`.

Each run also writes `summary.json` (wall-clock, peak memory, updates, divergence) for the cost table.

## Layout

```
src/
  envs.py           vectorized MinAtar wrapper (shared)
  networks.py       MinAtar Q-network (shared)
  logger.py         CSV logging, config dump, non-finite checks
  evaluate.py       greedy-ish evaluation (eps = 0.01)
  train.py          CLI entry point
  agents/           random_agent.py, dqn.py, stream_q.py, pqn.py
  components/       obgd.py, sparse_init.py, normalization.py  (ablation pieces)
tests/              quick checks for components
analysis/           aggregate.py: IQM + bootstrap CIs, plots
report/             report.md (paper source), references.bib, build.sh, figures/
scripts/            sweep scripts
figures/            final figures (committed)
results/            run outputs (small binned CSVs, committed)
```

## Attribution

All core components are implemented from scratch. Public implementations were used as references only:
[streaming-drl](https://github.com/mohmdelsayed/streaming-drl), [purejaxql](https://github.com/mttga/purejaxql), [CleanRL](https://github.com/vwxyzjn/cleanrl).
Specific consultations are logged below. Libraries: PyTorch, MinAtar (Young & Tian, 2019), NumPy, pandas, matplotlib.

### Attribution log

Add a row whenever a reference implementation or paper is consulted for a specific detail (ideas only, never copied code).

| Who | Source (file / section) | What we took (idea only) | Where in our code |
|---|---|---|---|
| Nikitha | Elsayed et al. (2024), SparseInit description in the paper | Sparsity 0.9 per unit, U(±1/√fan_in) init, zero biases | `src/components/sparse_init.py` |
| Nikitha | Gallici et al. (2025), PQN algorithm description | Peng Q(λ) targets over short rollouts, λ = 0.65, LayerNorm | `src/agents/pqn.py` |
| Nikitha | Sutton & Barto (2018), Ch. 12 | Watkins Q(λ) trace cut, forward/backward views | `src/agents/pqn.py` (`--returns watkins`, `--traces`) |
| Nikitha | Young & Tian (2019), MinAtar DQN settings | Buffer 100k, batch 32, target period 1000, RMSProp settings | `src/agents/dqn.py` |
