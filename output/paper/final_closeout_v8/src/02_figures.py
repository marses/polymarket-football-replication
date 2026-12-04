"""Figures for manuscript v8. Reads frozen tables. Does not rerun simulations."""
from __future__ import annotations

import os
from pathlib import Path

def _repo_root() -> Path:
    here = Path(__file__).resolve()
    for candidate in [here, *here.parents]:
        if (candidate / "REPLICATION_ROOT").exists():
            return candidate
    raise RuntimeError("REPLICATION_ROOT marker not found")


os.environ.setdefault("MPLCONFIGDIR", str(_repo_root() / "output/paper/final_closeout_v8/.mpl"))
os.environ.setdefault("XDG_CACHE_HOME", str(_repo_root() / "output/paper/final_closeout_v8/.cache"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = _repo_root()
OUT = ROOT / "output/paper/final_closeout_v8/figures"
OUT.mkdir(parents=True, exist_ok=True)
V8 = ROOT / "output/paper/final_v8_investigation"
PS = ROOT / "output/paper/final_persistence_skill"
NAVY, RUST, GOLD, SLATE = "#1f4e79", "#b86a2a", "#c4a35a", "#5c6b73"
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.labelsize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "figure.facecolor": "white",
})


def save(fig, name):
    fig.savefig(OUT / f"{name}.png", dpi=160, bbox_inches="tight")
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def fig1():
    g = pd.read_csv(PS / "tables/table_191_groups.csv")
    order = ["p001", "l001", "other_persistent_17", "reversing_38", "other_large_29", "other_outside_105"]
    labels = ["P001", "L001", "Other persistent\nlarge makers", "Reversing\nlarge makers", "Other large\nmakers", "Remaining\nlarge accounts"]
    g = g.set_index("group").loc[order]
    fig, ax = plt.subplots(figsize=(7.4, 4.2))
    colors = [NAVY, RUST, NAVY, GOLD, SLATE, SLATE]
    x = np.arange(len(order))
    vals = g.season_pnl.to_numpy() / 1e6
    ax.bar(x, vals, color=colors, width=0.72)
    ax.axhline(0, color="#222", lw=0.6)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Season profit, after recorded taker fees ($ million)")
    ax.set_title("Where the 191 large accounts' $8.77 million came from")
    for i, v in enumerate(vals):
        ax.text(i, v + (0.25 if v >= 0 else -0.55), f"{v:+.2f}", ha="center", va="bottom" if v >= 0 else "top", fontsize=8, color="#222")
    save(fig, "fig01_profit_decomposition")


def fig2():
    f = pd.read_csv(V8 / "tables/table_fixture_frontier.csv")
    f = f[f["slice"] == "all"]
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    ax.plot(f.min_fixtures, f.eligible, color=SLATE, marker="o", label="Wallets meeting the fixture floor in both club windows")
    ax.plot(f.min_fixtures, f.drop3, color=NAVY, marker="o", label="Still positive in both windows after deleting each window's three best fixtures")
    ax.set_xlabel("Minimum fixtures in each club window")
    ax.set_ylabel("Wallets")
    ax.set_title("The activity frontier")
    ax.legend(frameon=False, fontsize=8)
    save(fig, "fig02_activity_frontier")


def fig3():
    # Three periods, $ million, for the screens a reader has met.
    labels = ["Spring\nJan–May", "World Cup\nJun–Jul", "Autumn\nAug–Oct"]
    series = {
        "28 high-activity survivors": [2.529, 1.407, 0.662],
        "Spring screen, 40 fixtures": [None, 6.405, -4.610],
        "Pre-August screen of 64": [None, 9.84, 0.038],
    }
    # Spring profit of the spring screen is in-sample and large; omit the bar rather than imply a forward result.
    fig, ax = plt.subplots(figsize=(7.4, 4.3))
    width = 0.25
    xs = np.arange(3)
    colors = [NAVY, RUST, GOLD]
    for i, (name, vals) in enumerate(series.items()):
        y = [np.nan if v is None else v for v in vals]
        ax.bar(xs + (i - 1) * width, y, width=width, color=colors[i], label=name)
    ax.axhline(0, color="#222", lw=0.6)
    ax.annotate("+$0.04m", xy=(2 + width, 0.15), ha="center", va="bottom", fontsize=8, color="#6b5420")
    ax.set_xticks(xs)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Profit after recorded taker fees ($ million)")
    ax.set_title("The same season, read three ways")
    ax.legend(frameon=False, fontsize=8)
    save(fig, "fig03_three_periods")


def fig4():
    draws = pd.read_parquet(V8 / "data/frontier_counts_20000.parquet")
    d = draws.loc[draws["sample"] == "with_p001", "k100"].to_numpy()
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    bins = np.arange(0, max(d.max(), 30) + 2) - 0.5
    ax.hist(d, bins=bins, color=NAVY, alpha=0.85, label="Zero-average, common-fixture draws")
    ax.axvline(28, color=RUST, lw=1.6, label="Observed: 28")
    ax.axvspan(29, 40, color=GOLD, alpha=0.35, label="Stable-average central 95% (29 to 40)")
    ax.set_xlabel("Wallets positive in both club windows after deleting three fixtures, at the 100-fixture floor")
    ax.set_ylabel("Draws, out of 20,000")
    ax.set_title("Two benchmarks for the same survivor count")
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    save(fig, "fig04_skill_luck")


def fig5():
    # The same-token comparison that ignores price is kept in the text. It is not drawn here:
    # the common payout makes that bar a diagnostic, and it swamps the comparisons that can be read.
    labels = ["Same fixture,\nany contract", "Same token\nand price\n(79% of rows)", "Matched rows\nonly"]
    means = [0.83, 25.4, 31.1]
    lo = [0, 21, 25]
    hi = [3, 30, 38]
    observed = [28, 28, 30]
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    x = np.arange(len(labels))
    ax.bar(x, means, color=NAVY, width=0.62, label="Mean under the comparison")
    ax.vlines(x, lo, hi, color=GOLD, lw=2.4, label="Central 95 percent of draws")
    ax.scatter(x, observed, color=RUST, zorder=3, s=36, label="Observed count on that definition")
    for i, v in enumerate(observed):
        ax.text(i + 0.12, v + 0.6, str(v), color=RUST, fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("High-activity survivor count")
    ax.set_title("Position selection, then the same contract at a similar price")
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    ax.set_ylim(0, 42)
    save(fig, "fig05_position_selection")


def fig6():
    path = pd.read_csv(ROOT / "output/paper/final_empirical_closeout/tables/capital_hourly_paths.csv")
    # hour 0 is 2026-01-01 00:00 UTC
    fig, ax = plt.subplots(figsize=(7.4, 4.2))
    for group, color, label in [
        ("all_191", NAVY, "191 large accounts"),
        ("l001", RUST, "L001"),
        ("p001", GOLD, "P001"),
    ]:
        s = path[path.group == group]
        ax.plot(s.hour / 24, s.outstanding / 1e6, color=color, lw=1.0, label=label)
    ax.set_xlabel("Days from 1 January 2026")
    ax.set_ylabel("Outstanding acquisition cost ($ million)")
    ax.set_title("Cash still tied up in open positions")
    ax.legend(frameon=False, fontsize=8)
    save(fig, "fig06_capital")


def fig7():
    t = pd.read_csv(V8 / "tables/table_timing.csv")
    order = ["pre", "m00_15", "m15_30", "m30_45", "m45_60", "m60_75", "m75_90", "m90_105", "m105_120", "after_120"]
    nice = ["Before\nkickoff", "0–15", "15–30", "30–45", "45–60", "60–75", "75–90", "90–105", "105–120", "After\n120"]
    groups = [("P001", NAVY, "P001"), ("other_27", "#3d6f99", "Other high-activity makers"), ("L001", RUST, "L001"), ("symmetric_31", GOLD, "Reversing makers")]
    fig, ax = plt.subplots(figsize=(7.8, 4.4))
    width = 0.2
    x = np.arange(len(order))
    for i, (g, color, label) in enumerate(groups):
        s = t[t.group == g].set_index("bucket")
        y = [float(s.loc[b, "share"]) if b in s.index else 0 for b in order]
        ax.bar(x + (i - 1.5) * width, y, width=width, color=color, label=label)
    ax.set_xticks(x)
    ax.set_xticklabels(nice)
    ax.set_ylabel("Share of purchase dollars")
    ax.set_title("When the purchases happen")
    ax.legend(frameon=False, fontsize=8)
    save(fig, "fig07_timing")


def fig8():
    path = pd.read_csv(ROOT / "output/paper/final_empirical_closeout/tables/capital_hourly_paths.csv")
    fig, ax = plt.subplots(figsize=(7.4, 4.2))
    for group, color, label in [("p001", NAVY, "P001"), ("l001", RUST, "L001")]:
        s = path[path.group == group]
        ax.plot(s.hour / 24, s.outstanding / 1e6, color=color, lw=1.1, label=label)
    ax.axvspan(0, 151, color=NAVY, alpha=0.05)
    ax.axvspan(151, 212, color=RUST, alpha=0.08)
    ax.axvspan(212, 304, color=GOLD, alpha=0.10)
    ax.set_xlabel("Days from 1 January 2026")
    ax.set_ylabel("Outstanding acquisition cost ($ million)")
    ax.set_title("Two accounts: inventory rises during the tournament and is released")
    ax.legend(frameon=False, fontsize=8)
    save(fig, "fig08_two_accounts")


if __name__ == "__main__":
    fig1(); fig2(); fig3(); fig4(); fig5(); fig6(); fig7(); fig8()
    print("figures written", OUT)
