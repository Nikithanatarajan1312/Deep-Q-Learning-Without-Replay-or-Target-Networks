"""Shared helpers for the analysis scripts: load runs, final return, IQM + bootstrap CIs.

Final return = episode-weighted mean of train.csv `return_mean` over the last 5% of transitions.
IQM = mean of the middle 50% of seeds (Agarwal et al., 2021); with 5 seeds that is the middle 3.
CI = percentile bootstrap over seeds (one game at a time, so stratified = plain resampling).
"""
from __future__ import annotations

import glob
import json
import os
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from scipy.stats import trim_mean

RESULTS = "results"
FINAL_FRACTION = 0.05


def final_return(train_csv: str, fraction: float = FINAL_FRACTION) -> float:
    df = pd.read_csv(train_csv).dropna(subset=["return_mean"])
    cut = (1.0 - fraction) * df["transitions"].iloc[-1]
    tail = df[df["transitions"] > cut]
    return float(np.average(tail["return_mean"], weights=tail["episodes"]))


def last_eval(eval_csv: str) -> Optional[float]:
    if not os.path.exists(eval_csv):
        return None
    df = pd.read_csv(eval_csv)
    return float(df["eval_return_mean"].iloc[-1]) if len(df) else None


def load_runs(agent: str, game: str, tag: str, root: str = RESULTS) -> pd.DataFrame:
    """One row per seed: seed, final, eval, plus every summary.json field."""
    rows: List[Dict] = []
    for d in sorted(glob.glob(os.path.join(root, agent, game, tag, "seed*"))):
        train = os.path.join(d, "train.csv")
        if not os.path.exists(train):
            continue
        summary_path = os.path.join(d, "summary.json")
        summary = json.load(open(summary_path)) if os.path.exists(summary_path) else {}
        rows.append({"seed": int(os.path.basename(d)[4:]), "final": final_return(train),
                     "eval": last_eval(os.path.join(d, "eval.csv")), **summary})
    return pd.DataFrame(rows)


def iqm(x) -> float:
    return float(trim_mean(np.asarray(x, dtype=float), 0.25))


def iqm_ci(x, n_boot: int = 5000, level: float = 0.95, seed: int = 0):
    """(IQM, low, high) with a percentile bootstrap over seeds."""
    x = np.asarray(x, dtype=float)
    rng = np.random.default_rng(seed)
    boots = trim_mean(x[rng.integers(len(x), size=(n_boot, len(x)))], 0.25, axis=1)
    lo, hi = np.percentile(boots, [100 * (1 - level) / 2, 100 * (1 + level) / 2])
    return iqm(x), float(lo), float(hi)
