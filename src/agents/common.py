"""Pieces shared by all learning agents, so every agent follows identical controls."""
from __future__ import annotations

EPS_START, EPS_END, EPS_FRACTION = 1.0, 0.01, 0.05


def epsilon_at(t: int, total: int) -> float:
    """Linear 1.0 -> 0.01 over the first 5% of TOTAL transitions (summed over envs), then flat."""
    frac = min(1.0, t / (EPS_FRACTION * total))
    return EPS_START + frac * (EPS_END - EPS_START)


def watkins_trace_update(z, grads, gamma: float, lam: float, greedy: bool):
    """Keep the current gradient but cut the old trace for a non-greedy action."""
    decay = gamma * lam if greedy else 0.0
    return [decay * zi + gi for zi, gi in zip(z, grads)]
