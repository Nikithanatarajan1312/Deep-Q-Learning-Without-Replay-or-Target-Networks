"""Step 20: effect of the number of parallel environments N on PQN.

Writes
  report/figures/env_sweep.png     final return (IQM, 95% CI) vs N, controlled vs native, DQN/random refs
  report/figures/env_sweep_updates.png   same points against the number of gradient updates
  analysis/tables/env_sweep.{csv,md}     final return, eval, divergence, collapse per (game, batching, N)
  analysis/tables/cost.{csv,md}          updates, throughput, wall-clock, memory per agent config

Collapse: a seed whose final return is below 0.5 x the IQM of PQN N=128 controlled on the same game
(PQN's standard configuration). Divergence: summary.json `diverged` (non-finite loss/params).

Usage: python -m analysis.env_sweep [--games breakout asterix ...]
"""
from __future__ import annotations

import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from analysis.common import iqm, iqm_ci, load_runs
from src.envs import GAMES

NS = [1, 2, 8, 32, 128]
BATCHING = {"controlled": ("#257de0", "o"), "native": ("#f47230", "s")}  # categorical slots 1, 2
REF = "#6b6b6b"
FIG_DIR, TAB_DIR = "report/figures", "analysis/tables"
TITLES = {"asterix": "Asterix", "breakout": "Breakout", "freeway": "Freeway",
          "seaquest": "Seaquest", "space_invaders": "Space Invaders"}


def collect(games):
    rows, cost = [], []
    for g in games:
        ref = load_runs("pqn", g, "N128_controlled", budget=5_000_000)
        if ref.empty:
            continue
        threshold = 0.5 * iqm(ref["final"])
        for b in BATCHING:
            for n in NS:
                df = load_runs("pqn", g, f"N{n}_{b}", budget=5_000_000)
                if df.empty:
                    continue
                m, lo, hi = iqm_ci(df["final"])
                rows.append({"game": g, "batching": b, "N": n, "seeds": len(df),
                             "final_iqm": m, "ci_low": lo, "ci_high": hi,
                             "eval_iqm": iqm(df["eval"].dropna()),
                             "diverged": int(df["diverged"].sum()),
                             "collapsed": int((df["final"] < threshold).sum()),
                             "updates": int(df["updates"].mean())})
                cost.append(_cost_row(g, f"PQN N={n} {b}", df))
        for agent, label in [("dqn", "DQN"), ("random", "Random")]:
            df = load_runs(agent, g, "default", budget=5_000_000)
            if df.empty:
                continue
            m, lo, hi = iqm_ci(df["final"])
            rows.append({"game": g, "batching": agent, "N": 1, "seeds": len(df),
                         "final_iqm": m, "ci_low": lo, "ci_high": hi,
                         "eval_iqm": iqm(df["eval"].dropna()) if df["eval"].notna().any() else np.nan,
                         "diverged": int(df.get("diverged", pd.Series(dtype=bool)).sum()),
                         "collapsed": int((df["final"] < threshold).sum()),
                         "updates": int(df["updates"].mean()) if "updates" in df else 0})
            if agent == "dqn":
                cost.append(_cost_row(g, label, df))
    return pd.DataFrame(rows), pd.DataFrame(cost)


def _cost_row(game, config, df):
    return {"game": game, "config": config, "updates": int(df["updates"].mean()),
            "transitions_per_s": df["transitions_per_s"].mean(),
            "wallclock_h": df["wallclock_s"].mean() / 3600, "peak_memory_mb": df["peak_memory_mb"].mean()}


def _style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.spines["left"].set_color("#bdbdbd")
    ax.spines["bottom"].set_color("#bdbdbd")
    ax.tick_params(colors="#4a4a4a", labelsize=9)
    ax.grid(axis="y", color="#ececec", linewidth=0.8)
    ax.set_axisbelow(True)


def plot(summary: pd.DataFrame, x: str, path: str, xlabel: str):
    games = list(dict.fromkeys(summary["game"]))
    fig, axes = plt.subplots(1, len(games), figsize=(4.2 * len(games), 3.4), squeeze=False)
    for ax, g in zip(axes[0], games):
        s = summary[summary["game"] == g]
        for b, (color, marker) in BATCHING.items():
            d = s[s["batching"] == b].sort_values(x)
            ax.errorbar(d[x], d["final_iqm"], yerr=[d["final_iqm"] - d["ci_low"], d["ci_high"] - d["final_iqm"]],
                        color=color, marker=marker, markersize=6, linewidth=2, capsize=3,
                        elinewidth=1.2, markeredgecolor="white", markeredgewidth=1, label=f"PQN, {b}")
            if x == "N":  # direct label at the N=1 end
                first = d.iloc[0]
                ax.annotate(b, (first[x], first["final_iqm"]), xytext=(-6, 0), textcoords="offset points",
                            ha="right", va="center", fontsize=8, color="#4a4a4a")
        for ref, ls in [("dqn", "--"), ("random", ":")]:
            r = s[s["batching"] == ref]
            if not r.empty:
                y = r["final_iqm"].iloc[0]
                ax.axhline(y, color=REF, linestyle=ls, linewidth=1.2, label=ref.upper() if ref == "dqn" else "Random")
                right = x == "N"  # updates plot: label on the left, clear of the high-update points
                ax.annotate(f"{'DQN' if ref == 'dqn' else 'random'} {y:.1f}", (1.0 if right else 0.0, y),
                            xycoords=("axes fraction", "data"), xytext=(0 if right else 4, 3),
                            textcoords="offset points", ha="right" if right else "left", va="bottom",
                            fontsize=8, color=REF)
        ax.set_xscale("log", base=2 if x == "N" else 10)
        if x == "N":
            ax.set_xticks(NS)
            ax.set_xticklabels([str(n) for n in NS])
            ax.set_xlim(0.5, 200)
        ax.set_title(TITLES.get(g, g), fontsize=11, color="#1f1f1f")
        ax.set_xlabel(xlabel, fontsize=9, color="#4a4a4a")
        ax.set_ylim(bottom=0)
        _style(ax)
    axes[0][0].set_ylabel("final return (IQM, 95% CI)", fontsize=9, color="#4a4a4a")
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(labels), frameon=False, fontsize=9,
               bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def _fmt(v):
    return "-" if pd.isna(v) else f"{v:.1f}"


def write_tables(summary: pd.DataFrame, cost: pd.DataFrame):
    os.makedirs(TAB_DIR, exist_ok=True)
    summary.round(3).to_csv(os.path.join(TAB_DIR, "env_sweep.csv"), index=False)
    cost.round(2).to_csv(os.path.join(TAB_DIR, "cost.csv"), index=False)

    lines = ["| Game | Agent | N | Final return IQM [95% CI] | Eval IQM | Updates | Diverged | Collapsed |",
             "|---|---|---|---|---|---|---|---|"]
    for _, r in summary.iterrows():
        agent = f"PQN {r['batching']}" if r["batching"] in BATCHING else r["batching"].upper().replace("RANDOM", "Random")
        n = r["N"] if r["batching"] in BATCHING else "-"
        lines.append(f"| {TITLES.get(r['game'], r['game'])} | {agent} | {n} | "
                     f"{r['final_iqm']:.1f} [{r['ci_low']:.1f}, {r['ci_high']:.1f}] | {_fmt(r['eval_iqm'])} | "
                     f"{r['updates']:,} | {r['diverged']}/{r['seeds']} | {r['collapsed']}/{r['seeds']} |".replace("| 0 |", "| - |"))
    open(os.path.join(TAB_DIR, "env_sweep.md"), "w").write("\n".join(lines) + "\n")

    # cost is near-identical across games: average over games per config
    c = cost.groupby("config", sort=False)[["updates", "transitions_per_s", "wallclock_h", "peak_memory_mb"]].mean()
    lines = ["| Config | Updates | Transitions/s | Wall-clock (h) | Peak memory (MB) |", "|---|---|---|---|---|"]
    for cfg, r in c.iterrows():
        lines.append(f"| {cfg} | {int(r['updates']):,} | {r['transitions_per_s']:,.0f} | "
                     f"{r['wallclock_h']:.1f} | {r['peak_memory_mb']:.0f} |")
    open(os.path.join(TAB_DIR, "cost.md"), "w").write("\n".join(lines) + "\n")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--games", nargs="+", default=GAMES)
    args = p.parse_args()
    summary, cost = collect(args.games)
    os.makedirs(FIG_DIR, exist_ok=True)
    plot(summary, "N", os.path.join(FIG_DIR, "env_sweep.png"), "parallel environments N")
    plot(summary[summary["batching"].isin(list(BATCHING) + ["dqn", "random"])], "updates",
         os.path.join(FIG_DIR, "env_sweep_updates.png"), "gradient updates (log)")
    write_tables(summary, cost)
    print(open(os.path.join(TAB_DIR, "env_sweep.md")).read())
    print(open(os.path.join(TAB_DIR, "cost.md")).read())


if __name__ == "__main__":
    main()
