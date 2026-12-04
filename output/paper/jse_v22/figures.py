"""Figures for the Journal of Sports Economics submission (v19).

Figure 1: profit of the 191 large accounts by group (values as published).
Figure 2: the activity frontier.
Figure 3: the two benchmarks at the 100-fixture floor (v18 Figure 4, relabelled).
Figure 4: matched inventory, worst payoff and profit (v18 Figure 5, labels moved).
v18 Figure 3 is replaced by Table 4 of the manuscript.

Run on the project machine as is, or set PFW_PAPER_DIR to the output/paper folder.
"""

from __future__ import annotations

import os
from pathlib import Path

def _repo_root() -> Path:
    here = Path(__file__).resolve()
    for candidate in [here, *here.parents]:
        if (candidate / "REPLICATION_ROOT").exists():
            return candidate
    raise RuntimeError("REPLICATION_ROOT marker not found")


os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl-jse19")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

PAPER = Path(os.environ.get("PFW_PAPER_DIR", str(_repo_root() / "output/paper")))
OUT = Path(__file__).resolve().parent / "figures"
OUT.mkdir(parents=True, exist_ok=True)
NAVY, RUST, GOLD, SLATE = "#1f4e79", "#b86a2a", "#c4a35a", "#5c6b73"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.titlesize": 10,
    "axes.titleweight": "regular",
    "axes.labelsize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})


def save(fig, name: str) -> None:
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(OUT / f"{name}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def fig1() -> None:
    labels = ["P001\n(1)", "L001\n(1)", "Persistent\nmakers (17)", "Reversing\nmakers (38)", "Other\nmakers (29)", "Remaining\n(105)"]
    vals = np.array([3.20, 9.55, 1.47, 0.91, -0.96, -5.40])
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    colors = [NAVY, RUST, NAVY, GOLD, SLATE, SLATE]
    x = np.arange(len(labels))
    ax.bar(x, vals, color=colors, width=0.72)
    ax.axhline(0, color="#222", lw=0.6)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Season profit after taker fees ($ million)")
    ax.set_ylim(-7.4, 11.2)
    for i, value in enumerate(vals):
        if value >= 0:
            ax.text(i, value + 0.25, f"{value:+.2f}", ha="center", va="bottom", fontsize=8)
        else:
            ax.text(i, value - 0.25, f"{value:+.2f}".replace("-", "−"), ha="center", va="top", fontsize=8)
    fig.tight_layout()
    save(fig, "Figure_1")


def fig2() -> None:
    frame = pd.read_csv(PAPER / "final_v8_investigation/tables/table_fixture_frontier.csv")
    frame = frame.loc[frame["slice"].eq("all")]
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    ax.plot(frame.min_fixtures, frame.eligible, color=SLATE, marker="o", ms=4.5, label="Traded at least this many matches in both club periods")
    ax.plot(frame.min_fixtures, frame.drop3, color=NAVY, marker="o", ms=4.5, label="Still profitable in both after each period’s three most profitable matches are removed")
    ax.set_yscale("log")
    ax.set_yticks([1, 10, 100, 1000, 10000])
    ax.set_yticklabels(["1", "10", "100", "1,000", "10,000"])
    ax.set_ylim(0.8, 20000)
    ax.set_xlabel("Minimum matches in each club period")
    ax.set_ylabel("Number of wallets (log scale)")
    ax.legend(frameon=False, loc="upper right")
    fig.tight_layout()
    save(fig, "Figure_2")


def fig3() -> None:
    draws = pd.read_parquet(PAPER / "final_v8_investigation/data/frontier_counts_20000.parquet")
    counts = draws.loc[draws["sample"].eq("with_p001"), "k100"].to_numpy()
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    bins = np.arange(0, max(int(counts.max()), 42) + 2) - 0.5
    ax.hist(counts, bins=bins, color=NAVY, alpha=0.85)
    ax.axvline(28, color=RUST, lw=1.6)
    ax.axvspan(29, 40, color=GOLD, alpha=0.35)
    ax.set_xlabel("Wallets passing the deletion test at the 100-match level")
    ax.set_ylabel("Simulated seasons, out of 20,000")
    handles = [
        Patch(facecolor=NAVY, label="No-edge benchmark, 20,000 simulated seasons"),
        plt.Line2D([0], [0], color=RUST, lw=1.6, label="Observed: 28"),
        Patch(facecolor=GOLD, alpha=0.5, label="Constant-edge benchmark, central 95% of simulated seasons"),
    ]
    ax.legend(handles=handles, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.16))
    fig.tight_layout()
    save(fig, "Figure_3")


def fig4() -> None:
    features = pd.read_parquet(
        PAPER / "behavioural_taxonomy/feature_matrix.parquet",
        columns=["account", "matched_share_proportion", "worst_over_cost", "profit_per_purchase"],
    )
    if len(features) != 190 or features.account.eq("A124").any():
        raise SystemExit("Figure 4 expected the 190 accounts with World Cup fills")
    # label offsets in points: (panel A, panel B). P001 is the navy point, P002 the black one.
    marks = {
        "P001": (NAVY, (-30, 7), (-30, 8)),
        "L001": (RUST, (8, 6), (8, 6)),
        "P002": ("#1a1a1a", (5, -13), (4, -14)),
        "A153": ("#6b4f1d", (6, 8), (8, 8)),
    }
    x = features.matched_share_proportion * 100
    worst = features.worst_over_cost * 100
    profit = features.profit_per_purchase * 100
    ordinary = ~features.account.isin(marks)
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 4.15), sharex=True)
    panels = (
        (axes[0], worst, "Worst payoff over the 441 scores (% of cost)", "A. Holding both outcomes and worst payoff"),
        (axes[1], profit, "Archive profit per $100 purchased", "B. Holding both outcomes and realized profit"),
    )
    for ax, y, ylabel, title in panels:
        ax.scatter(x[ordinary], y[ordinary], s=16, color=SLATE, alpha=0.75, linewidths=0, zorder=2)
        ax.axhline(0, color="#222", lw=0.5, zorder=1)
        for account, (color, off_a, off_b) in marks.items():
            offset = off_a if ax is axes[0] else off_b
            row = features.loc[features.account.eq(account)].iloc[0]
            py = (row.worst_over_cost if ax is axes[0] else row.profit_per_purchase) * 100
            px = row.matched_share_proportion * 100
            ax.scatter([px], [py], s=36, color=color, zorder=3)
            ax.annotate(account, (px, py), textcoords="offset points", xytext=offset, fontsize=8, color=color)
        ax.set_xlim(-3, 103)
        ax.set_xlabel("Share of cost held on both outcomes (%)")
        ax.set_ylabel(ylabel)
        ax.set_title(title, fontsize=9)
    axes[0].set_ylim(-115, 12)
    axes[1].set_ylim(-40, 100)
    fig.tight_layout()
    save(fig, "Figure_4")


if __name__ == "__main__":
    fig1(); fig2(); fig3(); fig4()
    print("wrote", OUT)
