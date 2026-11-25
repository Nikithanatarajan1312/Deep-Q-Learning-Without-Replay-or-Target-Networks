"""Evaluation episodes with learning disabled and eps = 0.01 (owner: Nikitha).

TODO(N):
  - run `num_episodes` full episodes in a fresh single env (separate seed from training)
  - act eps-greedy with eps = 0.01 using `q_fn(obs) -> (1, A)` under torch.no_grad()
  - apply the agent's observation normalizer in eval mode if it has one (no stat updates!)
  - return mean / std of episodic return
"""
from __future__ import annotations

from typing import Callable, Dict

import torch


def evaluate(q_fn: Callable[[torch.Tensor], torch.Tensor], game: str, num_episodes: int,
             seed: int, epsilon: float = 0.01) -> Dict[str, float]:
    raise NotImplementedError("TODO(Nikitha): evaluation loop")
