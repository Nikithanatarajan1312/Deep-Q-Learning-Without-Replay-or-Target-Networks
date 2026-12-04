"""Build per-game learning curves and final-score tables from full-budget runs."""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from analysis.common import iqm_ci, load_runs
from src.envs import GAMES

AGENTS = {
    "Random": ("random", "default"),
    "DQN": ("dqn", "default"),
    "PQN N=1": ("pqn", "N1_controlled"),
    "PQN N=128": ("pqn", "N128_controlled"),
    "Streaming Q": ("streamq", "default"),
}
ABLATIONS = {
    "PQN": "", "Watkins returns": "_watkins", "Eligibility traces": "_traces",
    "Sparse init": "_sparse", "ObGD": "_obgd", "ObGD ($\\alpha=1$)": "_obgd_lr1", "Normalization": "_norm",
}


def summarize(game, name, runs, **extra):
    if runs.empty:
        return None
    score, low, high = iqm_ci(runs["final"])
    eval_score, _, _ = iqm_ci(runs["eval"].dropna())
    row = {"game": game, **extra, "configuration": name, "final_iqm": score,
           "ci_low": low, "ci_high": high, "eval_iqm": eval_score,
           "seeds_with_scores": int(runs["final"].notna().sum()),
           "seeds_recorded": len(runs), "diverged": int(runs["diverged"].sum())}
    for key in ("updates", "wallclock_s", "transitions_per_s", "peak_memory_mb"):
        row[key] = runs[key].mean() if key in runs else None
    return row


def eval_curve(runs, budget):
    scores = []
    for path in runs.loc[~runs["diverged"], "path"]:
        csv = Path(path) / "eval.csv"
        if not csv.exists() or not csv.stat().st_size:
            continue
        evaluation = pd.read_csv(csv)
        config = pd.read_json(Path(path) / "config.json", typ="series")
        interval = int(config["eval_every"])
        steps = (evaluation["transitions"] / interval).round().astype(int) * interval
        steps = steps.clip(upper=budget)
        scores.append(pd.Series(evaluation["eval_return_mean"].to_numpy(), index=steps).groupby(level=0).last())
    if not scores:
        return pd.DataFrame()
    rows = [(step, *iqm_ci(values)) for step, values in pd.concat(scores, axis=1).sort_index().iterrows()]
    return pd.DataFrame(rows, columns=["transitions", "score", "lo", "hi"])


def write_table(rows, stem):
    frame = pd.DataFrame(rows, columns=["game", *(["N"] if stem.name == "ablation" else []),
                                        "configuration", "final_iqm", "ci_low", "ci_high", "eval_iqm",
                                        "seeds_with_scores", "seeds_recorded", "diverged",
                                        "updates", "wallclock_s", "transitions_per_s", "peak_memory_mb"])
    frame.round(3).to_csv(stem.with_suffix(".csv"), index=False)
    lines = ["| Game | Configuration | Final training IQM [95% CI] | Final eval IQM | Scored / recorded | Diverged |",
             "|---|---|---|---|---:|---:|"]
    for row in rows:
        score = f"{row['final_iqm']:.1f} [{row['ci_low']:.1f}, {row['ci_high']:.1f}]" if row["seeds_with_scores"] else "—"
        eval_score = f"{row['eval_iqm']:.1f}" if np.isfinite(row["eval_iqm"]) else "—"
        label = row["configuration"] + (f" ($N={row['N']}$)" if "N" in row else "")
        game_title = row["game"].replace("_", " ").title()
        lines.append(f"| {game_title} | {label} | {score} | {eval_score} | "
                     f"{row['seeds_with_scores']} / {row['seeds_recorded']} | {row['diverged']} |")
    stem.with_suffix(".md").write_text("\n".join(lines) + "\n")


def plot_agents(curves, path):
    if not curves:
        return
    ncols = min(2, len(curves))
    nrows = (len(curves) + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, squeeze=False, figsize=(4.7 * ncols, 3.5 * nrows))
    colors = dict(zip((label for label in AGENTS if label != "Random"), plt.rcParams["axes.prop_cycle"].by_key()["color"]))
    legend = {}
    for index, (ax, (game, series)) in enumerate(zip(axes.flat, curves.items())):
        for label, data in series.items():
            x = data["transitions"].to_numpy() / 1e6
            line, = ax.plot(x, data["score"].to_numpy(), color=colors.get(label), label=label)
            legend.setdefault(label, line)
            ax.fill_between(x, data["lo"].to_numpy(), data["hi"].to_numpy(), color=line.get_color(), alpha=0.12)
        ax.set(title=game.replace("_", " ").title(), xlabel="Training transitions (millions)")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.25)
        if index % ncols == 0:
            ax.set_ylabel("Evaluation episode return (IQM)")
    for ax in axes.flat[len(curves):]:
        ax.set_visible(False)
    fig.legend(legend.values(), legend.keys(), ncol=min(4, len(legend)), loc="lower center", frameon=False, fontsize=8)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(path, dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--games", nargs="+", choices=GAMES, default=GAMES)
    parser.add_argument("--results-root", default="results")
    parser.add_argument("--budget", type=int, default=5_000_000)
    parser.add_argument("--tables-dir", type=Path, default=Path("analysis/tables"))
    parser.add_argument("--figures-dir", type=Path, default=Path("report/figures"))
    args = parser.parse_args()
    args.tables_dir.mkdir(parents=True, exist_ok=True)
    args.figures_dir.mkdir(parents=True, exist_ok=True)

    comparison, ablations, curves = [], [], {}
    for game in dict.fromkeys(args.games):
        for label, (agent, tag) in AGENTS.items():
            runs = load_runs(agent, game, tag, args.results_root, budget=args.budget)
            row = summarize(game, label, runs)
            if row is not None:
                comparison.append(row)
                curve = eval_curve(runs, args.budget)
                if not curve.empty:
                    curves.setdefault(game, {})[label] = curve
        for n in (1, 2):
            for label, suffix in ABLATIONS.items():
                runs = load_runs("pqn", game, f"N{n}_controlled{suffix}", args.results_root, budget=args.budget)
                row = summarize(game, label, runs, N=n)
                if row is not None:
                    ablations.append(row)

    write_table(comparison, args.tables_dir / "agent_comparison")
    write_table(ablations, args.tables_dir / "ablation")
    plot_agents(curves, args.figures_dir / "agent_comparison.png")
    print(f"Wrote {len(comparison)} comparison rows and {len(ablations)} ablation rows.")


if __name__ == "__main__":
    main()
