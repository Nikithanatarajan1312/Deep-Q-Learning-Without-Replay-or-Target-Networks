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
    if not os.path.getsize(train_csv):
        return float("nan")
    df = pd.read_csv(train_csv)
    if df.empty:
        return float("nan")
    cut = (1.0 - fraction) * df["transitions"].iloc[-1]
    tail = df[df["transitions"] > cut].dropna(subset=["return_mean"])
    if tail.empty:
        return float("nan")
    return float(np.average(tail["return_mean"], weights=tail["episodes"]))


def last_eval(eval_csv: str) -> Optional[float]:
    if not os.path.exists(eval_csv) or not os.path.getsize(eval_csv):
        return None
    df = pd.read_csv(eval_csv)
    return float(df["eval_return_mean"].iloc[-1]) if len(df) else None


def load_runs(agent: str, game: str, tag: str, root: str = RESULTS,
              budget: Optional[int] = None) -> pd.DataFrame:
    """One row per seed with its metrics. A budget filters out pilots and runs in progress."""
    rows: List[Dict] = []
    for d in sorted(glob.glob(os.path.join(root, agent, game, tag, "seed*"))):
        train = os.path.join(d, "train.csv")
        if not os.path.exists(train):
            continue
        summary_path = os.path.join(d, "summary.json")
        try:
            summary = _load_json(summary_path) if os.path.exists(summary_path) else {}
            if budget is not None and _load_json(os.path.join(d, "config.json"))["total_transitions"] != budget:
                continue
        except (FileNotFoundError, json.JSONDecodeError):
            continue
        if budget is not None:
            if agent == "random":
                if not os.path.getsize(train):
                    continue
                steps = pd.read_csv(train, usecols=["transitions"])["transitions"]
                if steps.empty or steps.iloc[-1] < budget:
                    continue
            elif not summary or (summary["transitions"] < budget and not summary["diverged"]):
                continue
        diverged = summary.get("diverged", False)
        rows.append({"seed": int(os.path.basename(d)[4:]), "path": d,
                     "final": float("nan") if diverged else final_return(train),
                     "eval": None if diverged else last_eval(os.path.join(d, "eval.csv")),
                     "diverged": diverged, **summary})
    return pd.DataFrame(rows)


def _load_json(path):
    with open(path) as file:
        return json.load(file)


def iqm(x) -> float:
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    return float(trim_mean(x, 0.25)) if len(x) else float("nan")


def iqm_ci(x, n_boot: int = 5000, level: float = 0.95, seed: int = 0):
    """(IQM, low, high) with a percentile bootstrap over seeds."""
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if not len(x):
        return (float("nan"),) * 3
    rng = np.random.default_rng(seed)
    boots = trim_mean(x[rng.integers(len(x), size=(n_boot, len(x)))], 0.25, axis=1)
    lo, hi = np.percentile(boots, [100 * (1 - level) / 2, 100 * (1 + level) / 2])
    return iqm(x), float(lo), float(hi)
