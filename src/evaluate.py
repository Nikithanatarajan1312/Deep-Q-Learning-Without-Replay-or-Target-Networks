"""Evaluation episodes with learning disabled and eps = 0.01.

Interface:
    evaluate(q_fn, game, num_episodes, seed, epsilon=0.01) -> {"eval_return_mean", "eval_return_std", ...}

`q_fn(obs) -> Q-values` takes a float tensor (1, C, 10, 10) and returns (1, A). The agent builds it
(e.g. with `make_q_fn`), including any observation normalization in *frozen* mode, so this
module needs to know nothing about the agent.

Evaluation uses its own env and RNG, seeded separately from training, so:
  - it never changes the training env or the training RNG state;
  - every evaluation of the same run sees the same env randomness, which makes evals across
    training directly comparable.
"""
from __future__ import annotations

from typing import Callable, Dict, Optional

import numpy as np
import torch

from src.envs import VecMinAtar

EVAL_STREAM = 1  # env seed stream reserved for evaluation (training uses 0)


def make_q_fn(net: torch.nn.Module, normalize_obs: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
              device: str = "cpu") -> Callable[[torch.Tensor], torch.Tensor]:
    """Wrap a Q-network (and optional frozen obs normalizer) into a q_fn for `evaluate`."""
    def q_fn(obs: torch.Tensor) -> torch.Tensor:
        obs = obs.to(device)
        if normalize_obs is not None:
            obs = normalize_obs(obs)
        return net(obs)
    return q_fn


@torch.no_grad()
def evaluate(q_fn: Callable[[torch.Tensor], torch.Tensor], game: str, num_episodes: int,
             seed: int, epsilon: float = 0.01, max_episode_steps: int = 10_000) -> Dict[str, float]:
    """Run `num_episodes` eps-greedy episodes without learning.

    Episodes longer than `max_episode_steps` are cut off (a near-perfect agent in some games can
    play almost forever); the cut-off return still counts, and `eval_truncated` reports how many.
    """
    env = VecMinAtar(game, num_envs=1, seed=seed, stream=EVAL_STREAM)
    rng = np.random.default_rng([seed, EVAL_STREAM])
    obs = env.reset()

    returns, lengths = [], []
    truncated = 0
    ep_return, ep_len = 0.0, 0
    while len(returns) < num_episodes:
        if rng.random() < epsilon:
            action = int(rng.integers(env.num_actions))
        else:
            action = int(q_fn(obs).argmax(dim=1).item())
        obs, reward, _, finished = env.step([action])
        ep_return += float(reward[0])
        ep_len += 1
        if finished:
            returns.append(finished[0][0])
            lengths.append(finished[0][1])
            ep_return, ep_len = 0.0, 0
        elif ep_len >= max_episode_steps:
            returns.append(ep_return)
            lengths.append(ep_len)
            truncated += 1
            obs = env.reset()
            ep_return, ep_len = 0.0, 0

    r = np.asarray(returns, dtype=np.float64)
    return {
        "eval_return_mean": float(r.mean()),
        "eval_return_std": float(r.std()),
        "eval_length_mean": float(np.mean(lengths)),
        "eval_episodes": len(returns),
        "eval_truncated": truncated,
    }
