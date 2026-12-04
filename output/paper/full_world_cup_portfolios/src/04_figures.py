"""Figures for the full World Cup portfolio reconstruction."""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import FIGURES, OUT, TABLES, ensure  # noqa: E402

ORDER = ["P001", "P002", "L001", "A153", "A077", "A059"]
LABEL = {"P001": "P001", "P002": "P002", "L001": "L001", "A153": "A153", "A077": "A077", "A059": "A059"}
COLORS = {"P001": "#1b4f72", "P002": "#5dade2", "L001": "#922b21", "A153": "#1e8449", "A077": "#b9770e", "A059": "#6c3483"}
FAMILY_COLORS = {
    "moneyline": "#1b4f72",
    "totals": "#148f77",
    "spreads": "#b9770e",
    "both_teams_to_score": "#7d3c98",
    "soccer_team_totals": "#1a5276",
    "soccer_exact_score": "#922b21",
    "half-time and other": "#b0b0b0",
}
MAIN = ["moneyline", "totals", "spreads", "both_teams_to_score", "soccer_team_totals", "soccer_exact_score"]


def style():
    plt.rcParams.update({
        "font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10,
        "figure.facecolor": "white", "axes.facecolor": "white",
        "axes.spines.top": False, "axes.spines.right": False, "savefig.bbox": "tight",
    })


def save(fig, name: str) -> None:
    fig.savefig(FIGURES / f"{name}.png", dpi=170)
    fig.savefig(FIGURES / f"{name}.pdf")
    plt.close(fig)


def composition(buy: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(8.6, 4.8), constrained_layout=True)
    bottom = np.zeros(len(ORDER))
    shares = buy.pivot(index="account", columns="family", values="share").fillna(0)
    other = shares.drop(columns=[c for c in MAIN if c in shares.columns], errors="ignore").sum(axis=1)
    for family in MAIN:
        vals = np.array([float(shares.loc[a, family]) if family in shares.columns and a in shares.index else 0 for a in ORDER])
        ax.bar(range(len(ORDER)), vals, bottom=bottom, color=FAMILY_COLORS[family], label=family.replace("soccer_", "").replace("_", " "))
        bottom += vals
    ax.bar(range(len(ORDER)), [float(other.get(a, 0)) for a in ORDER], bottom=bottom, color=FAMILY_COLORS["half-time and other"], label="half-time and other")
    ax.set_xticks(range(len(ORDER)))
    ax.set_xticklabels(ORDER)
    ax.set_ylabel("Share of archived purchase dollars")
    ax.set_ylim(0, 1)
    ax.set_title("What each account bought across the whole archived World Cup")
    ax.legend(ncol=2, frameon=False, fontsize=8)
    save(fig, "fig_purchase_composition")


def distributions(s: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.6), constrained_layout=True)
    data = [s.loc[s.account.eq(a), "grid_positive_share_unweighted"].dropna() * 100 for a in ORDER]
    axes[0].boxplot(data, tick_labels=ORDER, showfliers=False)
    axes[0].set_ylabel("Share of enumerated scores with profit above $1, %")
    axes[0].set_title("Unweighted score states, by match")
    data2 = [s.loc[s.account.eq(a), "grid_worst_over_cost"].dropna() * 100 for a in ORDER]
    axes[1].boxplot(data2, tick_labels=ORDER, showfliers=False)
    axes[1].axhline(0, color="black", linewidth=0.6)
    axes[1].set_ylabel("Worst score as % of full-time net cost")
    axes[1].set_title("Worst enumerated score, scaled by cost")
    fig.suptitle("Each match is one observation. These shares are not probabilities.")
    save(fig, "fig_score_state_distributions")


def stages(s: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.6), constrained_layout=True)
    x = np.arange(len(ORDER))
    for ax, col, title, scale in (
        (axes[0], "grid_positive_share_unweighted", "Median share of profitable scores", 1),
        (axes[1], "grid_worst_over_cost", "Median worst score / full-time cost", 1),
    ):
        g = s.loc[~s.knockout].groupby("account")[col].median()
        k = s.loc[s.knockout].groupby("account")[col].median()
        ax.bar(x - 0.18, [g[a] * scale for a in ORDER], width=0.36, color="#1b4f72", label="Group")
        ax.bar(x + 0.18, [k[a] * scale for a in ORDER], width=0.36, color="#922b21", label="Knockout")
        ax.set_xticks(x)
        ax.set_xticklabels(ORDER)
        ax.set_title(title)
        ax.axhline(0, color="black", linewidth=0.6)
    axes[0].set_ylim(0, 1.05)
    axes[0].legend(frameon=False)
    fig.suptitle("Group stage and knockout stage, same accounts")
    save(fig, "fig_group_vs_knockout")


def twenty(compare: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.6), constrained_layout=True)
    x = np.arange(len(ORDER))
    c = compare.set_index("account")
    axes[0].bar(x - 0.18, [c.loc[a, "original20_pnl_before_fees"] / 1e6 for a in ORDER], width=0.36, color="#b9770e", label="Original twenty")
    axes[0].bar(x + 0.18, [c.loc[a, "full_pnl_before_fees"] / 1e6 for a in ORDER], width=0.36, color="#1b4f72", label="Full archive")
    axes[0].axhline(0, color="black", linewidth=0.6)
    axes[0].set_ylabel("Profit before fees, $ million")
    axes[0].set_title("Profit")
    axes[0].legend(frameon=False, fontsize=8)
    axes[1].bar(x - 0.18, [c.loc[a, "original20_median_positive_share"] for a in ORDER], width=0.36, color="#b9770e", label="Original twenty")
    axes[1].bar(x + 0.18, [c.loc[a, "full_median_positive_share"] for a in ORDER], width=0.36, color="#1b4f72", label="Full archive")
    axes[1].set_ylim(0, 1.05)
    axes[1].set_ylabel("Median share of scores with profit above $1")
    axes[1].set_title("Breadth of the score grid")
    for ax in axes:
        ax.set_xticks(x)
        ax.set_xticklabels(ORDER)
    fig.suptitle("The original twenty matches beside the whole tournament")
    save(fig, "fig_original20_vs_full")


def capital(cap: pd.DataFrame, paper: dict) -> None:
    fig, ax = plt.subplots(figsize=(8.4, 4.6), constrained_layout=True)
    x = np.arange(len(ORDER))
    peak = cap.loc[cap.clock.eq("paper")].set_index("account")
    ax.bar(x - 0.18, [paper[a] / 1e6 for a in ORDER], width=0.36, color="#b0b0b0", label="Paper-tape peak")
    ax.bar(x + 0.18, [peak.loc[a, "peak"] / 1e6 for a in ORDER], width=0.36, color="#1b4f72", label="Archived World Cup book, paper clock")
    ax.set_xticks(x)
    ax.set_xticklabels(ORDER)
    ax.set_ylabel("Peak outstanding acquisition cost, $ million")
    ax.set_title("Peak cost of shares still held\nNot a verified bankroll")
    ax.legend(frameon=False, fontsize=8)
    save(fig, "fig_capital_peaks")


def paths(path: pd.DataFrame, reps: pd.DataFrame) -> None:
    order = ["before_kickoff", "kickoff", "kickoff_plus_60m", "platform_finished", "market_close"]
    labels = ["Before\nkickoff", "Kickoff", "Kickoff\n+ 60 min", "Platform\nfinished", "Close"]
    fig, ax = plt.subplots(figsize=(8.6, 4.8), constrained_layout=True)
    for account in ORDER:
        fixture = reps.set_index("account").loc[account, "fixture"]
        part = path.loc[path.account.eq(account) & path.fixture.eq(fixture)]
        ys = []
        for snap in order:
            row = part.loc[part.snapshot.eq(snap)]
            ys.append(float(row.worst_over_cost.iloc[0]) if len(row) and pd.notna(row.worst_over_cost.iloc[0]) else np.nan)
        ax.plot(range(len(order)), ys, marker="o", color=COLORS[account], label=f"{account}")
    ax.axhline(0, color="black", linewidth=0.6)
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels(labels)
    ax.set_ylabel("Worst score / full-time cost at that clock")
    ax.set_title("The match closest to each account's median purchase\nKickoff + 60 minutes is a clock time, not half-time")
    ax.legend(ncol=3, frameon=False, fontsize=8)
    save(fig, "fig_representative_paths")


def turnover(s: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(8.2, 4.8), constrained_layout=True)
    for account in ORDER:
        part = s.loc[s.account.eq(account)]
        ax.scatter(part.buy_cost / 1e6, part.actual_pnl_before_fees / 1e6, s=18, alpha=0.75, color=COLORS[account], label=account)
    ax.axhline(0, color="black", linewidth=0.6)
    ax.set_xlabel("Purchases on the match, $ million")
    ax.set_ylabel("Profit before fees, $ million")
    ax.set_title("Each point is one account on one match")
    ax.legend(ncol=3, frameon=False, fontsize=8)
    save(fig, "fig_profit_vs_turnover")


def maps(pay: pd.DataFrame, reps: pd.DataFrame) -> None:
    chosen = ["P001", "L001", "A153"]
    fig, axes = plt.subplots(2, 3, figsize=(11.2, 7.2), constrained_layout=True)
    for col, account in enumerate(chosen):
        meta = reps.set_index("account").loc[account]
        part = pay.loc[pay.account.eq(account) & pay.fixture.eq(meta.fixture)]
        grid = np.full((21, 21), np.nan)
        cost = float(part.full_time_cost.iloc[0])
        for row in part.itertuples(index=False):
            grid[int(row.home_goals), int(row.away_goals)] = row.full_time_profit
        hs, aws = [int(x) for x in str(meta.check_score).split("-")]
        for row_i, values, limits, unit in (
            (0, grid / 1e3, None, "$000"),
            (1, grid / cost if cost else grid * np.nan, (-1, 1), "Share of cost"),
        ):
            ax = axes[row_i, col]
            if limits is None:
                limit = np.nanpercentile(np.abs(values[np.isfinite(values)]), 98)
                vmin, vmax = -limit, limit
            else:
                vmin, vmax = limits
            image = ax.imshow(values.T, origin="lower", cmap="RdBu", vmin=vmin, vmax=vmax, interpolation="nearest")
            ax.scatter([hs], [aws], s=28, c="black", marker="x", linewidths=1.2)
            ax.set_xlim(-0.5, 10.5)
            ax.set_ylim(-0.5, 10.5)
            ax.set_title(f"{account}, {meta.stage}")
            fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04).set_label(unit)
        axes[1, col].set_xlabel("Home goals")
    axes[0, 0].set_ylabel("Away goals\nOwn dollar scale")
    axes[1, 0].set_ylabel("Away goals\nShare of this match's cost")
    fig.suptitle("Median-purchase match for three accounts\nBlack cross: the settled score. The highest contract line is 9.5, so scores above 10 repeat payoffs already in the grid. The bottom row uses one common scale.")
    save(fig, "fig_representative_payoff_maps")


def main() -> None:
    ensure()
    style()
    s = pd.read_parquet(OUT / "account_fixture_results.parquet")
    buy = pd.read_csv(TABLES / "family_buy_shares.csv")
    compare = pd.read_csv(OUT / "original20_vs_full.csv")
    cap = pd.read_csv(OUT / "capital_summary.csv")
    reps = pd.read_csv(TABLES / "representative_fixtures.csv")
    path = pd.read_parquet(OUT / "inventory_paths.parquet")
    pay = pd.read_parquet(OUT / "score_state_payoffs.parquet")
    import json
    paper = {row["account"]: row["paper_peak_outstanding"] for row in json.loads((OUT / "configuration.json").read_text())["accounts"]}
    composition(buy)
    distributions(s)
    stages(s)
    twenty(compare)
    capital(cap, paper)
    paths(path, reps)
    turnover(s)
    maps(pay, reps)
    print("figures", flush=True)


if __name__ == "__main__":
    main()
