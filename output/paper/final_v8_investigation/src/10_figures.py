"""Figures for the v8 investigation. Measured series are labelled as such."""
from __future__ import annotations

import os
import sys
from pathlib import Path

def _repo_root() -> Path:
    here = Path(__file__).resolve()
    for candidate in [here, *here.parents]:
        if (candidate / "REPLICATION_ROOT").exists():
            return candidate
    raise RuntimeError("REPLICATION_ROOT marker not found")


import matplotlib
matplotlib.use("Agg")
os.environ.setdefault("MPLCONFIGDIR", str(_repo_root() / "output/paper/final_v8_investigation/diagnostics/mpl"))
os.environ.setdefault("XDG_CACHE_HOME", str(_repo_root() / "output/paper/final_v8_investigation/diagnostics/cache"))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import DATA, FIGS, FLAGS, KW, TABLES  # noqa: E402

NAVY, RUST, GOLD, SLATE = "#1f4e79", "#b86a2a", "#c4a35a", "#5c6b73"
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.labelsize": 10,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
})


def save(fig, name):
    FIGS.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGS / f"{name}.png", dpi=160, bbox_inches="tight")
    fig.savefig(FIGS / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def money(ax, millions=True):
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, p: f"{v/1e6:.1f}" if millions else f"{v:,.0f}"))


def main() -> None:
    FIGS.mkdir(parents=True, exist_ok=True)
    flags = pd.read_parquet(FLAGS)
    k = pd.read_parquet(KW, columns=["proxy_wallet", "season_pnl"])
    d = k.merge(flags.loc[flags.is_191.eq(True), ["proxy_wallet"]], on="proxy_wallet")
    pnl = d.season_pnl.fillna(0).to_numpy()
    # Figure 1. Where the season profit sits.
    p001 = float(k.loc[k.proxy_wallet.isin(flags.loc[flags.is_p001.eq(True), "proxy_wallet"]), "season_pnl"].sum())
    l001 = float(k.loc[k.proxy_wallet.isin(flags.loc[flags.is_l001.eq(True), "proxy_wallet"]), "season_pnl"].sum())
    rest = pnl.sum() - p001 - l001
    gains = pnl[pnl > 0].sum() - p001 - l001
    losses = pnl[pnl < 0].sum()
    fig, ax = plt.subplots(figsize=(8.2, 4.4))
    labels = ["P001", "L001", "Other 189\ngains", "Other 189\nlosses", "Other 189\nnet", "All 191\nnet"]
    vals = [p001, l001, gains, losses, rest, pnl.sum()]
    colors = [NAVY, RUST, GOLD, SLATE, SLATE, NAVY]
    ax.bar(labels, vals, color=colors)
    ax.axhline(0, color="black", lw=0.6)
    ax.set_ylabel("Season profit after taker fees ($ million)")
    money(ax)
    ax.set_title("Two accounts make the large-account profit")
    fig.text(0.01, -0.02, "Measured season profit after recorded taker fees, before any maker rebate. The other 189 each bought at least $1 million and traded at least ten fixtures in both club windows.", fontsize=8, color=SLATE)
    save(fig, "figure_01_where_the_profit_is")

    # Figure 2. Three periods.
    tp = pd.read_csv(TABLES / "table_three_periods.csv")
    order = ["population_in_panel", "all_191", "P001", "L001", "other_189", "strict_28"]
    names = ["All wallets", "191 large", "P001", "L001", "Other 189", "Strict 28"]
    fig, ax = plt.subplots(figsize=(8.4, 4.6))
    x = np.arange(len(order))
    w = 0.25
    for i, (per, color) in enumerate((("early", NAVY), ("middle", RUST), ("late", GOLD))):
        vals = [float(tp.loc[tp.group == g, f"{per}_pnl"].iloc[0]) for g in order]
        ax.bar(x + (i - 1) * w, vals, width=w, color=color, label={"early": "January–May", "middle": "June–July", "late": "August–October"}[per])
    ax.axhline(0, color="black", lw=0.6)
    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.set_ylabel("Profit after taker fees ($ million)")
    money(ax)
    ax.legend(frameon=False, fontsize=8)
    ax.set_title("The same groups do not make money in every part of the season")
    fig.text(0.01, -0.04, "June–July includes the World Cup and the club matches still scheduled in those months. Profit is after recorded taker fees.", fontsize=8, color=SLATE)
    save(fig, "figure_02_three_periods")

    # Figure 6. Distribution. Drawn before the simulation figure so a missing sim file cannot block it.
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 4.2))
    axes[0].hist(pnl / 1e6, bins=40, color=NAVY)
    axes[0].axvline(0, color=RUST, lw=0.8)
    axes[0].set_xlabel("Season profit ($ million)")
    axes[0].set_ylabel("Wallets")
    axes[0].set_title("191 large accounts")
    ordered = np.sort(pnl)[::-1]
    axes[1].plot(np.arange(1, len(ordered) + 1), np.cumsum(ordered) / 1e6, color=NAVY)
    axes[1].axhline(0, color=SLATE, lw=0.6)
    axes[1].set_xlabel("Wallets, largest profit first")
    axes[1].set_ylabel("Cumulative profit ($ million)")
    axes[1].set_title("The net changes sign once L001 is removed")
    fig.text(0.01, -0.04, "Each point is one wallet's season profit. The curve adds them from the largest profit to the largest loss.", fontsize=8, color=SLATE)
    save(fig, "figure_06_distribution_191")

    # Figure 7. Timing and price.
    timing = pd.read_csv(TABLES / "table_timing.csv")
    price = pd.read_csv(TABLES / "table_price_bands.csv")
    buckets = ["pre", "m00_15", "m15_30", "m30_45", "m45_60", "m60_75", "m75_90", "m90_105", "m105_120", "after_120"]
    blabels = ["Before", "0–15", "15–30", "30–45", "45–60", "60–75", "75–90", "90–105", "105–120", "After 120"]
    bands = ["lt_05", "05_10", "10_20", "20_40", "40_60", "60_80", "80_90", "90_95", "95_98", "98_99", "99_995", "ge_995"]
    groups = ["P001", "L001", "P002", "other_27", "symmetric_31"]
    fig, axes = plt.subplots(2, 1, figsize=(8.6, 6.2), sharex=False)
    x = np.arange(len(buckets))
    for g, color in zip(groups, [NAVY, RUST, GOLD, SLATE, "#8a6a4a"]):
        sub = timing[timing.group == g].set_index("bucket")
        axes[0].plot(x, [float(sub.share.get(b, 0)) for b in buckets], marker="o", ms=3, color=color, label=g)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(blabels, rotation=45, ha="right")
    axes[0].set_ylabel("Share of purchase dollars")
    axes[0].legend(frameon=False, fontsize=8, ncol=5)
    axes[0].set_title("When the dollars are spent, relative to kickoff")
    x2 = np.arange(len(bands))
    for g, color in zip(groups, [NAVY, RUST, GOLD, SLATE, "#8a6a4a"]):
        sub = price[price.group == g].set_index("band")
        axes[1].plot(x2, [float(sub.share.get(b, 0)) for b in bands], marker="o", ms=3, color=color, label=g)
    axes[1].set_xticks(x2)
    axes[1].set_xticklabels(bands, rotation=45, ha="right")
    axes[1].set_ylabel("Share of purchase dollars")
    axes[1].set_title("The prices they pay")
    fig.text(0.01, -0.02, "Dollar-weighted. After 120 means more than 120 minutes after kickoff. It is not a recorded final whistle. Club markets have no platform-finish time.", fontsize=8, color=SLATE)
    save(fig, "figure_07_fingerprints")

    # Figure 4. P001 versus L001.
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 4.2))
    for ax, wallet, color in ((axes[0], "P001", NAVY), (axes[1], "L001", RUST)):
        sub = timing[timing.group == wallet].set_index("bucket")
        ax.bar(np.arange(len(buckets)), [float(sub.share.get(b, 0)) for b in buckets], color=color)
        ax.set_xticks(np.arange(len(buckets)))
        ax.set_xticklabels(blabels, rotation=45, ha="right", fontsize=7)
        ax.set_ylim(0, 0.45)
        ax.set_title(wallet)
        ax.set_ylabel("Share of purchase dollars")
    fig.suptitle("P001 trades through the match. L001 buys more before kickoff.", fontsize=11)
    save(fig, "figure_04_p001_l001_timing")

    # Figure 10. World Cup versus club, profit per purchase dollar.
    fig, ax = plt.subplots(figsize=(8.2, 4.4))
    show = ["all_191", "P001", "L001", "other_189", "strict_28", "other_27", "symmetric_31"]
    nice = ["191", "P001", "L001", "Other 189", "Strict 28", "Other 27", "Reversals 31"]
    x = np.arange(len(show))
    for i, (per, color) in enumerate((("early", NAVY), ("middle", RUST), ("late", GOLD))):
        vals = [float(tp.loc[tp.group == g, f"{per}_bp"].iloc[0]) for g in show]
        ax.bar(x + (i - 1) * 0.25, vals, width=0.25, color=color, label={"early": "Jan–May", "middle": "Jun–Jul", "late": "Aug–Oct"}[per])
    ax.axhline(0, color="black", lw=0.6)
    ax.set_xticks(x)
    ax.set_xticklabels(nice)
    ax.set_ylabel("Profit per purchase dollar (basis points)")
    ax.legend(frameon=False, fontsize=8)
    ax.set_title("A profit rate, not a dollar total")
    fig.text(0.01, -0.04, "Basis points of profit after taker fees per dollar purchased in that window. A large World Cup purchase can hide a large account-level gain and loss.", fontsize=8, color=SLATE)
    save(fig, "figure_10_rates")

    # Figure 8. Cash identity for the two accounts.
    fees = pd.read_csv(TABLES / "table_fees_by_group.csv").set_index("group")
    fig, ax = plt.subplots(figsize=(8.2, 4.4))
    # Show profit components that add to the net: settlement gain is not separated from residual.
    # Plot net, and the fee that was subtracted to reach it.
    names = ["P001", "L001", "Other 189"]
    keys = ["p001", "l001", "other_189"]
    net = [float(fees.loc[k, "pnl_after_fees"]) for k in keys]
    gross = [float(fees.loc[k, "pnl_before_fees"]) for k in keys]
    x = np.arange(len(names))
    ax.bar(x - 0.15, gross, width=0.3, color=GOLD, label="Before taker fees")
    ax.bar(x + 0.15, net, width=0.3, color=NAVY, label="After taker fees")
    ax.axhline(0, color="black", lw=0.6)
    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.set_ylabel("Season profit ($ million)")
    money(ax)
    ax.legend(frameon=False, fontsize=8)
    ax.set_title("Taker fees are large enough to flip the other 189")
    fig.text(0.01, -0.04, "Before means profit plus the recorded taker fee. Maker rebates are not included. Sales are inside both bars; they are not a separate profit.", fontsize=8, color=SLATE)
    save(fig, "figure_08_fees")

    # Figure 3. Frontier. Prefer the 20,000-draw file when it exists.
    path20 = TABLES / "table_common_fixture_20000.csv"
    if path20.exists():
        sim = pd.read_csv(path20)
        sim = sim[sim["sample"] == "with_p001"]
        src = "20,000 draws, seed 20261105"
    else:
        sim = pd.read_csv(str(_repo_root() / "output/paper/final_empirical_closeout/tables/table_05_common_fixture.csv"))
        sim = sim[(sim.spec == "within_window") & (sim.excludes_p001 == False)]
        src = "2,000 draws from the close-out, shown until the longer run is read"
    fig, ax = plt.subplots(figsize=(8.2, 4.6))
    ax.fill_between(sim.min_fixtures, sim.sim_p2_5, sim.sim_p97_5, color=GOLD, alpha=0.45, label="Central 95% of the zero-average draws")
    ax.plot(sim.min_fixtures, sim.sim_mean, color=RUST, label="Mean under the common-fixture null")
    ax.plot(sim.min_fixtures, sim.observed, color=NAVY, marker="o", label="Observed drop-three survivors")
    ax.set_xlabel("Minimum resolved fixtures in each club window")
    ax.set_ylabel("Wallets still positive after dropping three fixtures")
    ax.legend(frameon=False, fontsize=8)
    ax.set_title("High activity is where the survivor count leaves the null")
    fig.text(0.01, -0.04, f"Within each club window, whole fixtures are redrawn and every wallet on a fixture moves together. Each wallet is demeaned first. {src}.", fontsize=8, color=SLATE)
    save(fig, "figure_03_frontier")

    # Figure 9. Outstanding cost through the season, from the four-hour clock path already stored.
    path = pd.read_csv(str(_repo_root() / "output/paper/final_empirical_closeout/tables/capital_hourly_paths.csv"))
    fig, ax = plt.subplots(figsize=(8.4, 4.4))
    for g, color, label in (
        ("all_191", SLATE, "All 191"),
        ("other_189", GOLD, "Other 189"),
        ("l001", RUST, "L001"),
        ("p001", NAVY, "P001"),
    ):
        sub = path[path.group == g]
        # Daily mean of the hour samples, so the line is readable. The event-time peak is higher.
        day = sub.outstanding.to_numpy().reshape(-1, 24).mean(axis=1) if len(sub) % 24 == 0 else sub.outstanding.to_numpy()
        ax.plot(np.arange(len(day)), day / 1e6, color=color, label=label, lw=1.2)
    ax.set_xlabel("Day from 1 January 2026")
    ax.set_ylabel("Outstanding acquisition cost ($ million)")
    ax.legend(frameon=False, fontsize=8)
    ax.set_title("Cash tied up in open positions, not the sum of purchases")
    fig.text(0.01, -0.04, "Daily average of hour-boundary samples under kickoff plus four hours, or 60 minutes after the last fill, whichever is later. An event-time peak can be higher than this line. This is not the bankroll.", fontsize=8, color=SLATE)
    save(fig, "figure_09_outstanding")

    # Figure 11. Context. Our measured purchases against the external attributed volume, different definitions.
    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    ax.bar(["Our purchases\n1 Aug–23 Oct", "CopyGrade attributed\nvolume, events resolving\n1 Aug–23 Oct"], [833.1, 1360], color=[NAVY, GOLD])
    ax.set_ylabel("$ million")
    ax.set_title("Two football totals that are not the same quantity")
    fig.text(0.01, -0.08, "Ours is purchase notional on the corrected tape for kickoffs in the window. CopyGrade reports attributed volume on a graded wallet board for events resolving in the window. No coverage percentage is claimed.", fontsize=8, color=SLATE)
    save(fig, "figure_11_context")

    # Figure 5 is written by a later call if the clock table exists.
    clock = TABLES / "table_capital_clocks.csv"
    if clock.exists():
        c = pd.read_csv(clock)
        sub = c[(c.group == "all_191") & (c["mode"].notna())]
        # Season rows have no period column, or period is null.
        if "period" in sub.columns:
            sub = sub[sub.period.isna()]
        fig, ax = plt.subplots(figsize=(8.2, 4.4))
        ax.bar(sub["mode"], sub["avg_sum"] / 1e6, color=NAVY)
        ax.set_ylabel("Average outstanding cost, 191 accounts ($ million)")
        ax.tick_params(axis="x", rotation=45)
        ax.set_title("The settlement clock changes the stock of cash, not the profit")
        fig.text(0.01, -0.08, "h4_g60 is kickoff plus four hours, with a 60-minute hold after the last fill. last_* ignores kickoff and is a sensitivity, not the primary convention.", fontsize=8, color=SLATE)
        save(fig, "figure_05_capital_clocks")
    print("figures written", flush=True)


if __name__ == "__main__":
    main()
