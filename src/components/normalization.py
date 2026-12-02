"""Online observation normalization and reward scaling (Elsayed et al., 2024)."""
from __future__ import annotations

import torch


class RunningMoments:
    """Welford moments for a stream of batches, with dimension zero as the sample axis."""

    def __init__(self):
        self.count = 0
        self.mean = None
        self.m2 = None

    @torch.no_grad()
    def update(self, samples: torch.Tensor) -> None:
        n = len(samples)
        if self.mean is None:
            self.mean = torch.zeros_like(samples[0])
            self.m2 = torch.zeros_like(samples[0])
        total = self.count + n
        if n == 1:
            delta = samples[0] - self.mean
            self.mean.add_(delta / total)
            self.m2.add_(delta * (samples[0] - self.mean))
        else:
            var, mean = torch.var_mean(samples, dim=0, unbiased=False)
            delta = mean - self.mean
            self.mean.add_(delta * (n / total))
            self.m2.add_(var * n + delta.square() * (self.count * n / total))
        self.count = total

    def std(self) -> torch.Tensor:
        if self.count < 2:
            return torch.ones_like(self.mean)
        return (self.m2.div(self.count - 1).clamp_min_(0).add_(1e-8)).sqrt_()


class ObsNormalizer:
    def __init__(self):
        self.moments = RunningMoments()

    def update(self, obs: torch.Tensor) -> None:
        self.moments.update(obs)

    def normalize(self, obs: torch.Tensor) -> torch.Tensor:
        """Transform using the current statistics without counting the observation."""
        if self.moments.count == 0:
            return obs
        return (obs - self.moments.mean) / self.moments.std()


class RewardScaler:
    def __init__(self, gamma: float):
        self.gamma = gamma
        self.discounted = None
        self.moments = RunningMoments()

    @torch.no_grad()
    def scale(self, rewards: torch.Tensor, dones: torch.Tensor) -> torch.Tensor:
        if self.discounted is None:
            self.discounted = torch.zeros_like(rewards)
        self.discounted.mul_(self.gamma).add_(rewards)
        self.moments.update(self.discounted)
        self.discounted.masked_fill_(dones.bool(), 0)
        return rewards / self.moments.std()
