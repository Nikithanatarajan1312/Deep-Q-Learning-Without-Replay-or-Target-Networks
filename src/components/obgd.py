"""Overshooting-bounded gradient descent (Elsayed et al., 2024)."""
from __future__ import annotations

import math
from typing import Sequence

import torch


class ObGD:
    def __init__(self, params, lr: float, kappa: float):
        if not math.isfinite(lr) or lr <= 0 or not math.isfinite(kappa) or kappa <= 0:
            raise ValueError("ObGD requires positive, finite lr and kappa")
        self.params = list(params)
        self.lr = lr
        self.kappa = kappa

    @torch.no_grad()
    def _step(self, direction: Sequence[torch.Tensor], multiplier: float, bound_scale: float) -> float:
        l1_norm = sum(torch.linalg.vector_norm(d, ord=1) for d in direction).item()
        bound = self.kappa * bound_scale * l1_norm
        if not math.isfinite(bound) or not math.isfinite(multiplier):
            return float("nan")
        alpha = min(self.lr, 1 / bound) if bound > 0 else self.lr
        for param, d in zip(self.params, direction):
            param.add_(d, alpha=alpha * multiplier)
        return alpha

    def step(self, traces: Sequence[torch.Tensor], delta: float) -> float:
        """Apply the single-transition update and return the effective step size."""
        return self._step(traces, delta, max(abs(delta), 1.0))

    def step_batch(self, mean_abs_delta: float) -> float:
        """Use the negative mean loss gradient as the update direction.

        Factor out mean |delta| to define a batch trace, then apply the same
        cap as in the single-transition rule using mean |delta| as error.
        """
        if not math.isfinite(mean_abs_delta):
            return float("nan")
        scale = max(mean_abs_delta, 1.0) / mean_abs_delta if mean_abs_delta > 0 else 1.0
        return self._step([p.grad for p in self.params], -1.0, scale)
