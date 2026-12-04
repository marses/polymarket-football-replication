"""Figures for the six-account concentration and the 191-account census."""
from __future__ import annotations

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
import numpy as np
import pandas as pd

OUT = _repo_root() / "output/paper/portfolio_census_closeout"
FIG = OUT / "figures"
ORDER = ["P001", "P002", "L001", "A153", "A077", "A059"]
BLUE, RED, GOLD = "#1b4f72", "#922b21", "#b9770e"


def style() -> None:
    plt.rcParams.update({
        "font.size": 10, "axes.titlesize": 11, "figure.facecolor": "white",
        "axes.facecolor": "white", "axes.spines.top": False, "axes.spines.right": False,
        "savefig.bbox": "tight",
    })


def save(fig, name: str) -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / f"{name}.png", dpi=170)
    fig.savefig(FIG / f"{name}.pdf")
    plt.close(fig)


def concentration(conc: pd.DataFrame) -> None:
    c = conc.set_index("account").loc[ORDER]
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.6), constrained_layout=True)
    x = np.arange(len(ORDER))
    axes[0].bar(x - 0.18, c.top_1_share_of_gross_wins, width=0.36, color=GOLD, label="Largest win")
    axes[0].bar(x + 0.18, c.top_5_share_of_gross_wins, width=0.36, color=BLUE, label="Five largest wins")
    axes[0].set_ylim(0, 1)
    axes[0].set_ylabel("Share of gross winning-match profit")
    axes[0].set_title("How concentrated the winning matches are")
    axes[0].legend(frameon=False, fontsize=8)
    axes[1].bar(x, c.net_excluding_top_5_wins / 1e6, color=BLUE)
    axes[1].axhline(0, color="black", lw=0.6)
    axes[1].set_ylabel("Net profit after removing the five largest wins, $ million")
    axes[1].set_title("What remains after those five wins")
    for ax in axes:
        ax.set_xticks(x)
        ax.set_xticklabels(ORDER)
    fig.suptitle("Winning matches and the net. A high share of the net can mean the other wins are offset by losses.")
    save(fig, "fig_profit_concentration")


def breadth(census: pd.DataFrame) -> None:
    active = census.loc[census.matches_traded > 0]
    fig, ax = plt.subplots(figsize=(8.6, 4.6), constrained_layout=True)
    ax.hist(active.median_positive_state_share.dropna(), bins=20, color="#d5d8dc", edgecolor="white")
    colors = {"P001": BLUE, "P002": "#5dade2", "L001": RED, "A153": "#1e8449", "A077": GOLD, "A059": "#6c3483"}
    for account, color in colors.items():
        value = float(active.loc[active.account.eq(account), "median_positive_state_share"].iloc[0])
        ax.axvline(value, color=color, lw=1.6, label=account)
    ax.set_xlabel("Median match: share of 441 enumerated scores with profit above $1")
    ax.set_ylabel("Large accounts")
    ax.set_title("Breadth of the full-time book across the 190 accounts that traded\nNot a probability of profit")
    ax.legend(ncol=3, frameon=False, fontsize=8)
    save(fig, "fig_breadth_census")


def stages(census: pd.DataFrame) -> None:
    active = census.dropna(subset=["group_median_positive_share", "knockout_median_positive_share"])
    fig, ax = plt.subplots(figsize=(6.4, 6.0), constrained_layout=True)
    ax.scatter(active.group_median_positive_share, active.knockout_median_positive_share, s=16, color="#85929e", alpha=0.8)
    colors = {"P001": BLUE, "L001": RED, "A059": "#6c3483", "A153": "#1e8449"}
    for account, color in colors.items():
        row = active.loc[active.account.eq(account)]
        if row.empty:
            continue
        ax.scatter(row.group_median_positive_share, row.knockout_median_positive_share, s=46, color=color, label=account, zorder=3)
    ax.plot([0, 1], [0, 1], color="black", lw=0.6)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Group-stage median share of enumerated scores")
    ax.set_ylabel("Knockout median share of enumerated scores")
    ax.set_title("Does the score grid change between stages?\nEach point traded both stages. The line is no change.")
    ax.legend(frameon=False)
    save(fig, "fig_stage_breadth")


def main() -> None:
    style()
    concentration(pd.read_csv(OUT / "profit_concentration.csv"))
    census = pd.read_csv(OUT / "census_191.csv")
    breadth(census)
    stages(census)
    print("figures")


if __name__ == "__main__":
    main()
