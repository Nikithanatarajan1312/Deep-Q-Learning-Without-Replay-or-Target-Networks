"""Vectorized MinAtar wrapper shared by every agent (owner: Nikitha).

Observations are returned as float32 tensors of shape (N, C, 10, 10).
Environments auto-reset: when env i terminates, `step` returns the *first
observation of the next episode* in obs[i], and done[i] = True.
"""
from __future__ import annotations

from typing import List, Tuple

import numpy as np
import torch
from minatar import Environment

GAMES = ["asterix", "breakout", "freeway", "seaquest", "space_invaders"]


class VecMinAtar:
    def __init__(self, game: str, num_envs: int, seed: int, sticky_action_prob: float = 0.1,
                 stream: int = 0):
        """`stream` separates independent uses of the same run seed: 0 = training, 1 = evaluation.
        Each env i gets its own 32-bit seed derived from (seed, stream, i), so seeds never collide
        and never overflow."""
        assert game in GAMES, f"unknown game {game}"
        self.num_envs = num_envs
        self.envs: List[Environment] = []
        for i in range(num_envs):
            env = Environment(game, sticky_action_prob=sticky_action_prob)
            env_seed = int(np.random.SeedSequence([seed, stream, i]).generate_state(1)[0])
            env.seed(env_seed)
            self.envs.append(env)
        self.num_actions = self.envs[0].num_actions()
        self.obs_shape = (self.envs[0].state_shape()[2], 10, 10)  # (C, H, W)
        self._ep_returns = np.zeros(num_envs, dtype=np.float64)
        self._ep_lengths = np.zeros(num_envs, dtype=np.int64)

    def _obs(self, i: int) -> np.ndarray:
        return np.transpose(self.envs[i].state(), (2, 0, 1)).astype(np.float32)

    def reset(self) -> torch.Tensor:
        for env in self.envs:
            env.reset()
        self._ep_returns[:] = 0
        self._ep_lengths[:] = 0
        return torch.from_numpy(np.stack([self._obs(i) for i in range(self.num_envs)]))

    def step(self, actions) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, list]:
        """Returns obs, reward, done, and finished_episodes = [(return, length), ...]."""
        actions = np.asarray(actions).reshape(-1)
        rewards = np.zeros(self.num_envs, dtype=np.float32)
        dones = np.zeros(self.num_envs, dtype=np.float32)
        finished = []
        obs = []
        for i, env in enumerate(self.envs):
            r, done = env.act(int(actions[i]))
            rewards[i] = r
            dones[i] = float(done)
            self._ep_returns[i] += r
            self._ep_lengths[i] += 1
            if done:
                finished.append((self._ep_returns[i], int(self._ep_lengths[i])))
                self._ep_returns[i] = 0
                self._ep_lengths[i] = 0
                env.reset()
            obs.append(self._obs(i))
        return (
            torch.from_numpy(np.stack(obs)),
            torch.from_numpy(rewards),
            torch.from_numpy(dones),
            finished,
        )
