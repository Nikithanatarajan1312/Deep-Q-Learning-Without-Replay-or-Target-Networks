"""Plot the streaming-component ablation from analysis/tables/ablation.csv.

Usage: python -m analysis.ablation_plot
Writes report/figures/ablation.png.
"""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TABLE = os.path.join(ROOT, "analysis", "tables", "ablation.csv")
OUT = os.path.join(ROOT, "report", "figures", "ablation.png")

GAMES = ["breakout", "asterix", "freeway", "seaquest"]
TITLES = {"breakout": "Breakout", "asterix": "Asterix", "freeway": "Freeway", "seaquest": "Seaquest"}
CONFIGS = ["PQN", "Watkins returns", "Eligibility traces", "Sparse init", "Normalization", "ObGD", "ObGD ($\\alpha=1$)"]
LABELS = {"PQN": "PQN (base)"}
ENVS = {1: ("#257de0", "o"), 2: ("#f47230", "s")}
OFFSET = 0.17


def _style(ax):
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#bdbdbd")
    ax.tick_params(colors="#4a4a4a", labelsize=8, length=0)
    ax.grid(axis="x", color="#ececec", linewidth=0.8)
    ax.set_axisbelow(True)


def main():
    df = pd.read_csv(TABLE)
    configs = [c for c in CONFIGS if c in set(df["configuration"])]
    fig, axes = plt.subplots(1, len(GAMES), figsize=(10, 3.2), sharey=True)
    for ax, game in zip(axes, GAMES):
        g = df[df["game"] == game]
        base = g[(g["configuration"] == "PQN") & (g["N"] == 1)]["final_iqm"]
        if not base.empty:
            ax.axvline(base.iloc[0], color="#9e9e9e", linestyle="--", linewidth=1)
        for n, (color, marker) in ENVS.items():
            for i, config in enumerate(configs):
                row = g[(g["configuration"] == config) & (g["N"] == n)]
                if row.empty:
                    continue
                r = row.iloc[0]
                y = i + (OFFSET if n == 2 else -OFFSET)
                ax.plot([r["ci_low"], r["ci_high"]], [y, y], color=color, linewidth=1.6, solid_capstyle="round")
                ax.plot(r["final_iqm"], y, marker=marker, color=color, markersize=6,
                        markeredgecolor="white", markeredgewidth=1,
                        label=f"N = {n}" if i == 0 else None)
        ax.set_title(TITLES[game], fontsize=10, color="#1f1f1f")
        ax.set_xlim(left=0)
        ax.set_xlabel("final return (IQM, 95% CI)", fontsize=8, color="#4a4a4a")
        _style(ax)
    axes[0].set_yticks(range(len(configs)))
    axes[0].set_yticklabels([LABELS.get(c, c) for c in configs])
    axes[0].invert_yaxis()
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False, fontsize=9, bbox_to_anchor=(0.5, 0))
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    fig.savefig(OUT, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
