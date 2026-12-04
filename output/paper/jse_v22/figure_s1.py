"""Supplement Figure S1: worst loss as a World Cup match's purchases accumulate (median match per account).

Redraws the top row of fig_absolute_versus_percentage from dynamic_portfolio_economics with plain labels.
Run: PFW_PAPER_DIR=$HOME/mnt/paper python3 figure_s1.py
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

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import pandas as pd

PAPER = Path(os.environ.get("PFW_PAPER_DIR", str(_repo_root() / "output/paper")))
SRC = PAPER / "dynamic_portfolio_economics" / "account_match_dynamics.csv"
FIG = Path(__file__).resolve().parent / "figures"
ACCOUNTS = ["P001", "P002", "L001", "A153", "A018", "A033"]
COLORS = {"P001": "#1b4f72", "P002": "#5dade2", "L001": "#922b21", "A153": "#1e8449", "A018": "#148f77", "A033": "#7d3c98"}
ORDER = ["open", "25", "50", "75", "100"]
X = [0, 25, 50, 75, 100]

plt.rcParams.update({"font.size": 10, "axes.titlesize": 10.5, "axes.spines.top": False, "axes.spines.right": False})
prog = pd.read_csv(SRC, usecols=["account", "progress", "abs_exposure", "worst_over_fifo"])
fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.4))
for a in ACCOUNTS:
    part = prog.loc[prog.account.eq(a)]
    dollars = [part.loc[part.progress.eq(p), "abs_exposure"].median() / 1000 for p in ORDER]
    ratio = [100 * part.loc[part.progress.eq(p), "worst_over_fifo"].median() for p in ORDER]
    axes[0].plot(X, dollars, marker="o", ms=4, lw=1.6, color=COLORS[a], label=a)
    axes[1].plot(X, ratio, marker="o", ms=4, lw=1.6, color=COLORS[a], label=a)
axes[0].set_title("A. Worst loss over the 441 scores")
axes[0].set_ylabel("Thousands of dollars")
axes[0].yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
axes[1].set_title("B. Worst payoff as a share of the cost still held")
axes[1].set_ylabel("Percent of cost still held")
axes[1].set_ylim(-105, 5)
for ax in axes:
    ax.set_xticks(X)
    ax.set_xticklabels(["First\npurchase", "25%", "50%", "75%", "100%"])
    ax.set_xlabel("Share of the account's purchases on the match")
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="lower center", ncol=6, frameon=False, bbox_to_anchor=(0.5, -0.02))
fig.tight_layout(rect=(0, 0.07, 1, 1))
FIG.mkdir(exist_ok=True)
fig.savefig(FIG / "Figure_S1.png", dpi=200)
fig.savefig(FIG / "Figure_S1.pdf")
print("wrote", FIG / "Figure_S1.png")
