"""Run directory, config dump, binned CSV logging, non-finite checks.

train.csv has ONE ROW PER `log_every` TRANSITIONS (default 10k), not one per episode,
so a 5M-transition run is ~500 rows (~50 KB) and results/ can be committed to git.
Columns: wallclock_s, transitions, episodes, return_mean, return_std, length_mean,
         <any extra stats, averaged over the bin>, diverged
"Final return" = episode-weighted mean of return_mean over the last 5% of transitions.
"""
from __future__ import annotations

import csv
import json
import math
import os
import time
from collections import defaultdict
from typing import Dict, List, Optional

import numpy as np
import torch


def make_run_dir(root: str, agent: str, game: str, tag: str, seed: int) -> str:
    path = os.path.join(root, agent, game, tag, f"seed{seed}")
    if os.path.exists(path) and os.listdir(path):
        raise FileExistsError(f"{path} already exists - refusing to overwrite")
    os.makedirs(path, exist_ok=True)
    return path


def save_config(run_dir: str, config: Dict) -> None:
    with open(os.path.join(run_dir, "config.json"), "w") as f:
        json.dump(config, f, indent=2)


class CSVLogger:
    """Plain row-per-call CSV writer (used for eval.csv)."""

    def __init__(self, run_dir: str, name: str):
        self.path = os.path.join(run_dir, f"{name}.csv")
        self._file = open(self.path, "w", newline="")
        self._writer: Optional[csv.DictWriter] = None
        self.t0 = time.time()

    def log(self, row: Dict) -> None:
        row = {"wallclock_s": round(time.time() - self.t0, 2), **row}
        row = {k: (float(f"{v:.5g}") if isinstance(v, float) else v) for k, v in row.items()}
        if self._writer is None:
            self._writer = csv.DictWriter(self._file, fieldnames=list(row.keys()))
            self._writer.writeheader()
        self._writer.writerow(row)
        self._file.flush()

    def close(self) -> None:
        self._file.close()


class TrainLogger:
    """Binned training log. Usage inside an agent loop:

        log = TrainLogger(run_dir)
        log.episode(ret, length)                  # whenever an episode finishes
        log.stat(q_abs_mean=..., td_abs_mean=...)  # whenever you have them (e.g. per update)
        log.step(t)                               # every env step, t = total transitions so far
        log.close(t)
    """

    def __init__(self, run_dir: str, log_every: int = 10_000, stat_keys: Optional[List[str]] = None):
        """`stat_keys`: every stat this agent will ever log, so the CSV columns are fixed up front
        (a stat first seen after the header is written raises instead of being silently dropped)."""
        self._csv = CSVLogger(run_dir, "train")
        self.stat_keys = list(stat_keys or [])
        self.log_every = log_every
        self._next = log_every
        self._returns: List[float] = []
        self._lengths: List[int] = []
        self._stats = defaultdict(list)
        self._fields: Optional[List[str]] = None
        self.diverged = False

    def episode(self, ret: float, length: int) -> None:
        self._returns.append(float(ret))
        self._lengths.append(int(length))

    def stat(self, **kv: float) -> None:
        for k, v in kv.items():
            v = float(v)
            if not math.isfinite(v):
                self.diverged = True
            self._stats[k].append(v)

    def step(self, t: int) -> None:
        if t >= self._next:
            self._flush(t)
            while self._next <= t:
                self._next += self.log_every

    def _flush(self, t: int) -> None:
        r = np.array(self._returns) if self._returns else None
        row = {
            "transitions": t,
            "episodes": len(self._returns),
            "return_mean": round(float(r.mean()), 4) if r is not None else "",
            "return_std": round(float(r.std()), 4) if r is not None else "",
            "length_mean": round(float(np.mean(self._lengths)), 2) if r is not None else "",
        }
        for k in self.stat_keys:
            row[k] = float(f"{np.mean(self._stats[k]):.5g}") if self._stats.get(k) else ""  # 5 sig. digits
        for k in self._stats:
            if k not in self.stat_keys:
                raise KeyError(f"stat '{k}' not declared in TrainLogger(stat_keys=...)")
        if self._fields is None:  # first row fixes the column set
            self._fields = list(row.keys())
        row = {k: row.get(k, "") for k in self._fields}
        row["diverged"] = int(self.diverged)
        self._csv.log(row)
        self._returns.clear()
        self._lengths.clear()
        self._stats.clear()

    def close(self, t: int) -> None:
        if self._returns or self._stats:
            self._flush(t)
        self._csv.close()


def peak_memory_mb() -> float:
    """Peak resident memory of this process in MB (macOS reports bytes, Linux reports KB)."""
    import resource
    import sys
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return rss / 2**20 if sys.platform == "darwin" else rss / 2**10


def save_summary(run_dir: str, **info) -> None:
    """Write summary.json: wall-clock, peak memory, divergence, plus anything agent-specific."""
    info = {"peak_memory_mb": round(peak_memory_mb(), 1), **info}
    with open(os.path.join(run_dir, "summary.json"), "w") as f:
        json.dump(info, f, indent=2)


def is_diverged(model: Optional[torch.nn.Module] = None, *values: float) -> bool:
    """True if any parameter or given scalar (e.g. Q-value, TD error) is non-finite."""
    if any(not math.isfinite(float(v)) for v in values):
        return True
    if model is not None:
        return any(not torch.isfinite(p).all() for p in model.parameters())
    return False
