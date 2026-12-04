"""Figures for the close-out. Reads the tables this folder has already written."""
from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parents[1] / ".mpl"))
os.environ.setdefault("XDG_CACHE_HOME", str(Path(__file__).resolve().parents[1] / ".cache"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import DATA, FIGS, TABLES

NAVY, RUST, GOLD, SLATE = "#1f4e79", "#b86a2a", "#c4a35a", "#5c6b73"
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "pdf.fonttype": 42,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.titlesize": 12,
    "axes.labelsize": 10,
    "figure.dpi": 140,
})


def save(fig, name):
    FIGS.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(FIGS / f"{name}.png", bbox_inches="tight")
    fig.savefig(FIGS / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def money(ax, ylabel):
    ax.set_ylabel(ylabel)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _p: f"{x/1e6:.1f}"))


def fig1():
    t = pd.read_csv(TABLES / "table_01_two_accounts.csv").set_index("group")
    labels = ["P001", "L001", "Other 189"]
    vals = [t.loc["p001", "season_pnl"], t.loc["l001", "season_pnl"], t.loc["other_189", "season_pnl"]]
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    colors = [NAVY, RUST, SLATE]
    ax.bar(labels, [v / 1e6 for v in vals], color=colors, width=0.7)
    ax.axhline(0, color="black", lw=0.6)
    ax.set_ylabel("Season profit, $ million")
    ax.set_title("Two accounts made the profit. The other 189 large accounts lost money.")
    for i, v in enumerate(vals):
        ax.text(i, v / 1e6 + (0.25 if v > 0 else -0.45), f"${v/1e6:.2f}m", ha="center", fontsize=9)
    fig.text(0.01, -0.02, "Profit after recorded taker fees, before any maker rebate. The 191 accounts each bought at least $1 million and traded at least 10 fixtures in both club windows.", fontsize=8, color=SLATE)
    save(fig, "figure_01_two_accounts")


def fig2():
    t = pd.read_csv(TABLES / "table_02_p5.csv").set_index("group")
    periods = [("early_sum", "January–May"), ("middle_sum", "World Cup"), ("late_sum", "August–October")]
    groups = [("p001", "P001"), ("p002", "P002"), ("remaining_26", "Other 26")]
    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    x = np.arange(len(periods))
    width = 0.24
    colors = [NAVY, RUST, GOLD]
    for i, (g, lab) in enumerate(groups):
        vals = [t.loc[g, col] / 1e6 for col, _ in periods]
        ax.bar(x + (i - 1) * width, vals, width, label=lab, color=colors[i])
    ax.set_xticks(x)
    ax.set_xticklabels([lab for _, lab in periods])
    ax.set_ylabel("Profit, $ million")
    ax.set_title("Inside the 28, two accounts are the club-season profit")
    ax.legend(frameon=False)
    ax.axhline(0, color="black", lw=0.6)
    fig.text(0.01, -0.02, "The 28 were selected because both club windows stayed positive after their three best fixtures were removed. P002 is the next largest club-window profit after P001.", fontsize=8, color=SLATE)
    save(fig, "figure_02_p5_periods")


def fig3():
    t = pd.read_csv(TABLES / "table_04_frontier.csv")
    fig, ax = plt.subplots(figsize=(7.4, 4.4))
    for sl, lab, col in (("all", "All drop-three survivors", NAVY), ("without_p001", "Without P001", RUST)):
        s = t[t.slice == sl]
        ax.plot(s.min_fixtures, s.drop3, marker="o", color=col, label=lab)
    ax.set_xlabel("Minimum fixtures in each club window")
    ax.set_ylabel("Wallets positive in both windows after dropping three")
    ax.set_title("The survivor count falls quickly once the activity requirement rises")
    ax.legend(frameon=False)
    fig.text(0.01, -0.02, "Drop-three removes each wallet's three largest fixture profits inside the window before the sign is tested. The floors were not chosen to minimise a tail probability.", fontsize=8, color=SLATE)
    save(fig, "figure_03_frontier")


def fig4():
    path = DATA / "frontier_simulation_counts.parquet"
    if not path.exists():
        return
    d = pd.read_parquet(path)
    d = d[(d.spec == "within_window") & (~d.excludes_p001.astype(bool))]
    if "k100" not in d.columns or d.empty:
        return
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    ax.hist(d.k100, bins=30, color=SLATE, edgecolor="white")
    obs = 28
    ax.axvline(obs, color=RUST, lw=1.5, label="Observed, 28")
    ax.set_xlabel("Simulated drop-three survivors at 100 fixtures in each window")
    ax.set_ylabel("Simulations")
    ax.set_title("Common-fixture benchmark at the 100-fixture line")
    ax.legend(frameon=False)
    fig.text(0.01, -0.02, "Each draw resamples fixtures inside the window. Every wallet on a drawn fixture keeps that fixture's residual. The count is not a probability of skill.", fontsize=8, color=SLATE)
    save(fig, "figure_04_common_fixture")


def fig5():
    path = DATA / "capital_wallets_event.parquet"
    if not path.exists():
        return
    w = pd.read_parquet(path)
    w = w[w["mode"] == "grace_60"]
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    ax.scatter(w.avg, w.peak, s=18, color=SLATE, alpha=0.8, label="Other wallets")
    for flag, lab, col in (("is_p001", "P001", NAVY), ("is_l001", "L001", RUST)):
        s = w[w[flag]]
        if len(s):
            ax.scatter(s.avg, s.peak, s=60, color=col, label=lab, zorder=3)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Average outstanding acquisition cost, $")
    ax.set_ylabel("Peak outstanding acquisition cost, $")
    ax.set_title("Profit is not plotted against turnover. This is cost still open.")
    # The user asked profit versus average cost. Redo as profit vs average.
    plt.close(fig)
    # Need profit. Join from the anonymised or k via flags is already in the parquet? No pnl column.
    # Use a side file if present.
    pnl_path = DATA / "wallet_pnl.parquet"
    if not pnl_path.exists():
        return
    pnl = pd.read_parquet(pnl_path, columns=["proxy_wallet", "season_pnl"])
    w = w.merge(pnl, on="proxy_wallet", how="left")
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    ax.scatter(w.avg.clip(lower=1), w.season_pnl / 1e6, s=16, color=SLATE, alpha=0.75)
    for flag, lab, col in (("is_p001", "P001", NAVY), ("is_l001", "L001", RUST)):
        s = w[w[flag]]
        if len(s):
            ax.scatter(s.avg.clip(lower=1), s.season_pnl / 1e6, s=70, color=col, label=lab, zorder=3)
    ax.set_xscale("log")
    ax.axhline(0, color="black", lw=0.6)
    ax.set_xlabel("Average outstanding acquisition cost, $, log scale")
    ax.set_ylabel("Season profit, $ million")
    ax.set_title("Season profit against the cash still tied up in inventory")
    ax.legend(frameon=False)
    fig.text(0.01, -0.02, "Baseline clock: the later of kickoff plus four hours and the last fill plus 60 minutes. FIFO cost. This is not a return on a bankroll.", fontsize=8, color=SLATE)
    save(fig, "figure_05_profit_vs_cost")


def fig6():
    path = TABLES / "capital_hourly_paths.csv"
    if not path.exists():
        return
    d = pd.read_csv(path)
    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    # hour 0 is 2026-01-01. Plot daily mean to keep the line readable, and say so.
    for g, lab, col in (("p001", "P001", NAVY), ("l001", "L001", RUST), ("all_191", "All 191, summed", GOLD)):
        s = d[d.group == g].sort_values("hour")
        if s.empty:
            continue
        day = s.groupby(s.hour // 24).outstanding.mean()
        ax.plot(day.index, day.values / 1e6, color=col, label=lab, lw=1.2)
    ax.set_xlabel("Day from 1 January 2026")
    ax.set_ylabel("Outstanding acquisition cost, $ million")
    ax.set_title("Daily average of the hourly outstanding cost")
    ax.legend(frameon=False)
    fig.text(0.01, -0.02, "The 191 line is the sum of the accounts at the same hour, then averaged within the day. It is not the sum of the individual peaks. Baseline settlement clock.", fontsize=8, color=SLATE)
    save(fig, "figure_06_capital_path")


def fig7():
    t = pd.read_csv(TABLES / "table_01_two_accounts.csv").set_index("group")
    groups = [
        ("other_persistent_17", "Other 17 persistent"),
        ("reversing_38", "38 reversing"),
        ("other_large_29", "Other 29 makers"),
        ("other_outside_105", "105 outside the maker screen"),
    ]
    periods = [("early_sum", "Jan–May"), ("middle_sum", "World Cup"), ("late_sum", "Aug–Oct")]
    fig, ax = plt.subplots(figsize=(8.0, 4.6))
    x = np.arange(len(groups))
    width = 0.22
    colors = [NAVY, RUST, GOLD]
    for i, (col, lab) in enumerate(periods):
        vals = [t.loc[g, col] / 1e6 for g, _ in groups]
        ax.bar(x + (i - 1) * width, vals, width, label=lab, color=colors[i])
    ax.axhline(0, color="black", lw=0.6)
    ax.set_xticks(x)
    ax.set_xticklabels([lab for _, lab in groups], rotation=15, ha="right")
    ax.set_ylabel("Profit, $ million")
    ax.set_title("The other large accounts, without P001 and L001")
    ax.legend(frameon=False)
    fig.text(0.01, -0.02, "P001 is removed from the persistent makers, so that bar is the other 17. L001 is removed from the accounts outside the maker screen, so that bar is the other 105.", fontsize=8, color=SLATE)
    save(fig, "figure_07_other_groups")


def fig8():
    ours = pd.read_csv(TABLES / "table_13_our_window_by_sport.csv")
    # CopyGrade series that overlap our sports, from the 23 October 2026 article. Their volume is not our purchases.
    theirs = pd.DataFrame({
        "sport": ["epl", "lal", "ucl", "sea", "uel", "bun"],
        "copygrade_volume_m": [292, 264, 247, 116, 75, 70],
    })
    m = ours.merge(theirs, on="sport", how="inner")
    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    x = np.arange(len(m))
    ax.bar(x - 0.18, m.buy / 1e6, 0.36, color=NAVY, label="Our purchases, kickoff 1 Aug–23 Oct")
    ax.bar(x + 0.18, m.copygrade_volume_m, 0.36, color=GOLD, label="CopyGrade volume, events resolving 1 Aug–23 Oct")
    ax.set_xticks(x)
    ax.set_xticklabels(m.sport.str.upper())
    ax.set_ylabel("$ million")
    ax.set_title("Same dates, different volume definitions")
    ax.legend(frameon=False, fontsize=8)
    fig.text(0.01, -0.04, "CopyGrade figures are the 23 October 2026 article. They are not audited against our tape. Nations League and MLS are in their soccer total and not in this chart. No coverage percentage is implied.", fontsize=8, color=SLATE)
    save(fig, "figure_08_external_volume")


def main():
    fig1(); fig2(); fig3(); fig4(); fig5(); fig6(); fig7(); fig8()
    print("figures written", flush=True)


if __name__ == "__main__":
    main()
