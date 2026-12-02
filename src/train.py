"""Single entry point: python -m src.train --agent {random,dqn,streamq,pqn} --game breakout ..."""
from __future__ import annotations

import argparse
import random

import numpy as np
import torch

from src.logger import make_run_dir, save_config


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--agent", required=True, choices=["random", "dqn", "streamq", "pqn"])
    p.add_argument("--game", default="breakout")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--total-transitions", type=int, default=5_000_000)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--lr", type=float, default=None, help="agent default if omitted")
    p.add_argument("--lam", type=float, default=None, help="lambda; agent default if omitted")
    p.add_argument("--eval-every", type=int, default=100_000, help="in transitions")
    p.add_argument("--eval-episodes", type=int, default=10)
    p.add_argument("--results-root", default="results")
    p.add_argument("--tag", default=None, help="run sub-folder name; auto if omitted")
    p.add_argument("--device", default="cpu", help="cpu / mps / cuda (small nets are usually fastest on cpu)")
    p.add_argument("--threads", type=int, default=1, help="torch threads per run; keep 1 when running many in parallel")
    # PQN
    p.add_argument("--num-envs", type=int, default=1)
    p.add_argument("--rollout-len", type=int, default=8)
    p.add_argument("--batching", choices=["controlled", "native"], default="controlled")
    p.add_argument("--minibatch", type=int, default=128)
    # Ablation switches (streaming components added to PQN)
    p.add_argument("--obgd", action="store_true")
    p.add_argument("--kappa", type=float, default=2.0)
    p.add_argument("--sparse-init", action="store_true")
    p.add_argument("--returns", choices=["peng", "watkins"], default="peng",
                   help="PQN lambda-return type: peng (no cut, PQN default) or watkins (cut after non-greedy)")
    p.add_argument("--traces", action="store_true",
                   help="backward-view Watkins eligibility traces (online updates) instead of lambda-returns")
    p.add_argument("--normalize", action="store_true", help="obs + reward normalization")
    p.add_argument("--no-layer-norm", action="store_true")
    args = p.parse_args()
    for name in ("total_transitions", "eval_every", "eval_episodes", "threads",
                 "num_envs", "rollout_len", "minibatch"):
        if getattr(args, name) < 1:
            p.error(f"--{name.replace('_', '-')} must be positive")
    if args.agent == "streamq" and args.num_envs != 1:
        p.error("streamq uses exactly one training environment")
    return args


def default_tag(a: argparse.Namespace) -> str:
    if a.agent != "pqn":
        return "default"
    parts = [f"N{a.num_envs}", a.batching]
    parts += [name for name, on in [("watkins", a.returns == "watkins" and not a.traces),
                                    ("traces", a.traces), ("obgd", a.obgd),
                                    ("sparse", a.sparse_init), ("norm", a.normalize)] if on]
    return "_".join(parts)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    torch.set_num_threads(args.threads)
    args.tag = args.tag or default_tag(args)
    run_dir = make_run_dir(args.results_root, args.agent, args.game, args.tag, args.seed)
    save_config(run_dir, vars(args))

    if args.agent == "random":
        from src.agents.random_agent import run
    elif args.agent == "dqn":
        from src.agents.dqn import run
    elif args.agent == "streamq":
        from src.agents.stream_q import run
    else:
        from src.agents.pqn import run
    run(args, run_dir)
    print(f"done -> {run_dir}")


if __name__ == "__main__":
    main()
