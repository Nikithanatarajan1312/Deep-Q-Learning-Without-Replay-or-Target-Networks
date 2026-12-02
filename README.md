# Deep Q-Learning Without Replay Buffers or Target Networks

CSCE 642 (Fall 2026) course project: Nikitha Natarajan & Simantini Rembhotkar.

We compare **DQN**, **Streaming Q(λ)** (Elsayed et al., 2024) and **PQN** (Gallici et al., 2025) on MinAtar. We sweep PQN's number of parallel environments (128 → 1) under a controlled update budget, and test whether streaming components (ObGD, sparse init, eligibility traces, normalization) recover performance at low parallelism.

- Report source: [report/report.md](report/report.md). Build it with `bash report/build.sh` (needs pandoc + LaTeX).

## Setup

Python 3.9+; everything runs on CPU.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m tests.test_components                                              # component tests
python -m src.train --agent random --game breakout --total-transitions 20000 --results-root "$(mktemp -d)"
```

## Running one agent

Every run is one command: `python -m src.train --agent <agent> --game <game> --seed <k> [options]`.
Games: `asterix`, `breakout`, `freeway`, `seaquest`, `space_invaders`. Default budget: 5M transitions.

```bash
# DQN baseline: replay buffer + target network (MinAtar settings of Young & Tian, 2019)
python -m src.train --agent dqn --game breakout --seed 0

# PQN: N parallel envs, no buffer, no target network
python -m src.train --agent pqn --game breakout --num-envs 128 --batching controlled --seed 0
python -m src.train --agent pqn --game breakout --num-envs 1   --batching native     --seed 0

# PQN + streaming components (ablation arms; combine freely)
python -m src.train --agent pqn --game breakout --num-envs 1 --returns watkins --seed 0  # cut lambda-return after non-greedy actions
python -m src.train --agent pqn --game breakout --num-envs 1 --traces          --seed 0  # backward-view online traces
python -m src.train --agent pqn --game breakout --num-envs 1 --sparse-init     --seed 0  # sparse initialisation

# Streaming Q(lambda)
python -m src.train --agent streamq --game breakout --seed 0
```

Useful options: `--total-transitions 50000` for a quick check, `--eval-every` / `--eval-episodes` for evaluation,
`--tag` to name the run folder, `--lr` / `--lam` to override the agent defaults.
`--batching controlled` = one update per 128 transitions on a minibatch of 128 (same for every N);
`--batching native` = one update per rollout on the whole rollout (batch 8N), as in the PQN paper.

To test Streaming Q before a full run, use a temporary results directory:

```bash
python -m src.train --agent streamq --game breakout --seed 0 --total-transitions 20000 \
  --eval-every 10000 --eval-episodes 3 --results-root "$(mktemp -d)"
```

Stream Q uses a single environment, sparse initialization, running observation/reward scaling,
Watkins traces, and ObGD with `--lr 1 --lam 0.8 --kappa 2` by default.
PQN's `--obgd` switches its optimizer, while `--normalize` enables observation/reward scaling.
With PQN, `--traces` updates every vector step in either batching mode.

## Reproducing the experiments

To list or run the remaining five-seed experiments for the primary comparison:

```bash
python -m scripts.run_remaining --games breakout asterix --suite all --dry-run
python -m scripts.run_remaining --games breakout asterix --suite all --jobs 5
```

Use `--suite streamq`, `--suite ablation`, or `--suite baselines` to run one part.
For the full five-game study, pass `--games breakout asterix freeway seaquest space_invaders`.
The launcher skips recorded outcomes, including numerical divergence, and preserves interrupted
run directories. Job output goes to `logs/`.

Each script runs 5 seeds per configuration in parallel (`jobs` = runs at once; logs go to `logs/`).
Approximate times are on one laptop (Apple M4, 10 runs at once).

| Experiment | Command | Time |
|---|---|---|
| Random baseline, all games | `bash scripts/random_baseline.sh 5` | ~10 min |
| PQN learning-rate sweep (Breakout, N=128) | `bash scripts/lr_sweep.sh 8` | ~30 min |
| PQN env sweep, N ∈ {128, 32, 8, 2, 1}, both batchings | `bash scripts/sweep_envs.sh "breakout asterix" "controlled native" 8` | ~5 h per 2 games |
| DQN | `bash scripts/dqn_runs.sh "breakout asterix" 10` | ~14 h |
| PQN ablation at low N (arms: `watkins`, `traces`, `sparse`, `obgd`, `norm`; combine with `+`) | `bash scripts/ablation.sh breakout "1 2" "watkins sparse traces" 10` | fast arms ~1 h; `traces` ~7-14 h |

## Outputs and analysis

Each run writes `results/<agent>/<game>/<tag>/seed<k>/`:

- `config.json`: every argument of the run
- `train.csv`: one row per 10k transitions (episodes, mean/std return, loss, |Q|, |TD error|, divergence flag)
- `eval.csv`: evaluation every 100k transitions (10 episodes, eps = 0.01, separate env seeds)
- `summary.json`: updates, wall-clock time, transitions/s, peak memory, divergence

Runs are small (~20 KB), so `results/` is committed and every figure can be rebuilt without rerunning anything:

```bash
python -m analysis.env_sweep   # report/figures/env_sweep*.png + analysis/tables/{env_sweep,cost}.{csv,md}
python -m analysis.aggregate --games breakout asterix  # comparison plot and comparison/ablation tables
bash report/build.sh           # report/report.pdf (needs pandoc + LaTeX)
```

"Final return" = episode-weighted mean training return over the last 5% of transitions; results are the
interquartile mean (IQM) over seeds with 95% percentile-bootstrap confidence intervals (Agarwal et al., 2021).
The comparison includes full-budget outcomes available at the time of the analysis. The table records
how many seeds contributed scores and how many diverged.

## Layout

```
src/
  envs.py           vectorized MinAtar wrapper (sticky actions 0.1, auto-reset, per-env seeds)
  networks.py       shared Q-network (conv 16 -> FC 128, LayerNorm)
  logger.py         binned CSV logging, run summary, non-finite checks
  evaluate.py       evaluation loop (eps = 0.01, separate seed stream)
  train.py          CLI entry point
  agents/           random_agent.py, dqn.py, pqn.py, stream_q.py, common.py (eps schedule)
  components/       sparse_init.py, obgd.py, normalization.py (streaming components)
tests/              component tests
analysis/           common.py (loading, IQM, bootstrap CIs), env_sweep.py, aggregate.py
scripts/            experiment launchers
report/             report.md (paper source), references.bib, build.sh, figures/
results/            run outputs (committed)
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
| Streaming Q implementation | Elsayed et al. (2024), Algorithms 3–6 and 8 and Appendix F.2 | ObGD step bound, running moments, Watkins loop, MinAtar hyperparameters | `src/components/obgd.py`, `src/components/normalization.py`, `src/agents/stream_q.py` |
