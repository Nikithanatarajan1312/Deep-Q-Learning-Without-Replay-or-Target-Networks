"""Uniform-random policy: lower reference + end-to-end smoke test of env/logger."""
from __future__ import annotations

import numpy as np

from src.envs import VecMinAtar
from src.logger import TrainLogger


def run(args, run_dir: str) -> None:
    env = VecMinAtar(args.game, num_envs=1, seed=args.seed)
    rng = np.random.default_rng(args.seed)
    log = TrainLogger(run_dir)
    env.reset()
    for t in range(1, args.total_transitions + 1):
        _, _, _, finished = env.step(rng.integers(env.num_actions, size=1))
        for ret, length in finished:
            log.episode(ret, length)
        log.step(t)
    log.close(args.total_transitions)
