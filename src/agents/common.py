"""Pieces shared by all learning agents, so every agent follows identical controls."""
from __future__ import annotations

EPS_START, EPS_END, EPS_FRACTION = 1.0, 0.01, 0.05


def epsilon_at(t: int, total: int) -> float:
    """Linear 1.0 -> 0.01 over the first 5% of TOTAL transitions (summed over envs), then flat."""
    frac = min(1.0, t / (EPS_FRACTION * total))
    return EPS_START + frac * (EPS_END - EPS_START)
