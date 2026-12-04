"""The ten figures for the persistence and skill investigation."""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import FIGS, INV, TABLES, V8  # noqa: E402

plt.rcParams.update({
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.labelsize": 11,
    "figure.dpi": 140,
})
NAVY, RUST, GOLD, SLATE = "#1f4e79", "#b86a2a", "#c4a35a", "#5c6b73"


def save(fig, name: str) -> None:
    FIGS.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(FIGS / f"{name}.png")
    fig.savefig(FIGS / f"{name}.pdf")
    plt.close(fig)


def fig_transitions() -> None:
    tr = pd.read_csv(TABLES / "table_transitions.csv")
    sub = tr[(tr.cohort == "spring_ge10") & (tr.from_state == "positive")]
    order = [("middle", "World Cup"), ("late", "Autumn")]
    states = ["positive", "negative", "inactive"]
    labels = ["Still positive", "Turned negative", "Did not trade"]
    colors = [NAVY, RUST, SLATE]
    fig, ax = plt.subplots(figsize=(8.2, 4.6))
    x = np.arange(len(order))
    width = 0.24
    for i, (st, lab, col) in enumerate(zip(states, labels, colors)):
        vals = []
        for score, _ in order:
            row = sub[(sub.score == score) & (sub.to_state == st)]
            vals.append(int(row.n.sum()))
        ax.bar(x + (i - 1) * width, vals, width, label=lab, color=col)
    ax.set_xticks(x)
    ax.set_xticklabels([b for _, b in order])
    ax.set_ylabel("Wallets that were positive in the spring")
    ax.set_title("A positive spring does not decide the next period")
    ax.legend(frameon=False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    save(fig, "figure_01_transitions")


def fig_dollars() -> None:
    g = pd.read_csv(TABLES / "table_191_groups.csv")
    names = {
        "p001": "P001",
        "l001": "L001",
        "other_persistent_17": "Other 17 persistent makers",
        "reversing_38": "38 reversing makers",
        "other_large_29": "29 other large makers",
        "other_outside_105": "Other 105 accounts",
    }
    g["label"] = g.group.map(names).fillna(g.group)
    g = g.sort_values("season_pnl")
    fig, ax = plt.subplots(figsize=(8.6, 4.8))
    colors = [RUST if v < 0 else NAVY for v in g.season_pnl]
    ax.barh(g.label, g.season_pnl / 1e6, color=colors)
    ax.axvline(0, color="black", lw=0.6)
    ax.set_xlabel("Season profit after taker fees, $ million")
    ax.set_title("Two accounts make the profit of the 191")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    save(fig, "figure_02_dollars")


def fig_frontier() -> None:
    fr = pd.read_csv(TABLES / "table_frontiers.csv")
    a = fr[(fr.kind == "fixtures") & (fr.slice == "all")]
    fig, ax = plt.subplots(figsize=(8.2, 4.6))
    ax.plot(a.threshold, a.drop3, color=NAVY, marker="o", label="Drop-three survivors")
    ax.plot(a.threshold, a.positive_both, color=GOLD, marker="o", label="Positive in both windows")
    ax.set_xlabel("Minimum resolved fixtures in each club window")
    ax.set_ylabel("Wallets")
    ax.set_title("The survivor count falls as the activity bar rises")
    ax.legend(frameon=False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    save(fig, "figure_03_frontier")


def fig_null() -> None:
    cf = pd.read_csv(V8 / "tables/table_common_fixture_20000.csv")
    cf = cf[cf["sample"] == "with_p001"]
    fig, ax = plt.subplots(figsize=(8.2, 4.8))
    ax.fill_between(cf.min_fixtures, cf.sim_p2_5, cf.sim_p97_5, color=GOLD, alpha=0.45, label="Central 95% of draws")
    ax.plot(cf.min_fixtures, cf.sim_mean, color=RUST, label="Mean under the common-fixture null")
    ax.plot(cf.min_fixtures, cf.observed, color=NAVY, marker="o", label="Observed drop-three survivors")
    ax.set_xlabel("Minimum resolved fixtures in each club window")
    ax.set_ylabel("Wallets")
    ax.set_title("High activity is where the count leaves the zero-average null")
    ax.legend(frameon=False, fontsize=9)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    save(fig, "figure_04_common_fixture")


def fig_two_nulls() -> None:
    b = pd.read_csv(INV / "tables/table_d_benchmarks.csv")
    zero = b[b["null"] == "independent_zero_mean"]
    stable = b[b["null"] == "independent_stable_mean"]
    fig, ax = plt.subplots(figsize=(8.2, 4.8))
    ax.plot(zero.min_fixtures, zero["mean"], color=RUST, marker="o", label="Zero-average, wallets drawn separately")
    ax.plot(stable.min_fixtures, stable["mean"], color=GOLD, marker="o", label="Stable average, same wallets")
    ax.plot(zero.min_fixtures, zero.observed_drop3, color=NAVY, marker="o", label="Observed")
    ax.set_xlabel("Minimum resolved fixtures in each club window")
    ax.set_ylabel("Wallets")
    ax.set_title("28 survivors are high for a zero average and ordinary for a stable one")
    ax.legend(frameon=False, fontsize=9)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    save(fig, "figure_05_two_nulls")


def fig_peer() -> None:
    paths = {
        "Same fixture": V8 / "data/peer_same_fixture.parquet",
        "Same token, similar price": V8 / "data/peer_same_token_price.parquet",
    }
    fig, ax = plt.subplots(figsize=(8.2, 4.8))
    for lab, path, col in (("Same fixture", paths["Same fixture"], RUST), ("Same token, similar price", paths["Same token, similar price"], NAVY)):
        s = pd.read_parquet(path)["survivors"]
        # The same-fixture mass sits at 0-3. The price cell sits near 25.
        ax.hist(s, bins=30, density=True, histtype="step", linewidth=1.8, color=col, label=lab)
    ax.axvline(28, color=GOLD, lw=1.6, label="Observed, 28")
    ax.set_xlabel("Drop-three survivors at the 100-fixture line")
    ax.set_ylabel("Density")
    ax.set_title("The same match is rare. The same contract and price is not")
    ax.legend(frameon=False, fontsize=9)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    save(fig, "figure_06_peer")


def fig_deciles() -> None:
    d = pd.read_csv(TABLES / "table_deciles.csv")
    d = d[d.rank_by == "spring_pnl"]
    fig, ax = plt.subplots(figsize=(8.2, 4.6))
    colors = [RUST if v < 0 else NAVY for v in d.autumn_pnl]
    ax.bar(d.decile, d.autumn_pnl / 1e6, color=colors)
    ax.axhline(0, color="black", lw=0.6)
    ax.set_xlabel("Spring profit decile, 1 = worst, among wallets with at least 10 spring fixtures")
    ax.set_ylabel("Autumn profit of those who traded, $ million")
    ax.set_title("The best spring decile lost the most in the autumn")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    save(fig, "figure_07_deciles")


def fig_three() -> None:
    t = pd.read_csv(V8 / "tables/table_three_periods.csv")
    want = ["P001", "L001", "other_27", "other_189"]
    labels = ["P001", "L001", "Other 27", "Other 189"]
    t = t.set_index("group").loc[want]
    fig, ax = plt.subplots(figsize=(8.4, 4.8))
    x = np.arange(len(want))
    width = 0.24
    for i, (col, lab, color) in enumerate((
        ("early_pnl", "Spring", NAVY),
        ("middle_pnl", "World Cup", GOLD),
        ("late_pnl", "Autumn", RUST),
    )):
        ax.bar(x + (i - 1) * width, t[col] / 1e6, width, label=lab, color=color)
    ax.axhline(0, color="black", lw=0.6)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Profit after taker fees, $ million")
    ax.set_title("The three periods are not the same result")
    ax.legend(frameon=False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    save(fig, "figure_08_three_periods")


def fig_style() -> None:
    s = pd.read_csv(TABLES / "table_style_by_period.csv")
    want = ["P001", "P002", "L001", "other_26", "reversing_38"]
    labels = ["P001", "P002", "L001", "Other 26", "Reversing makers"]
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 4.6), sharey=True)
    for ax, col, title in (
        (axes[0], "maker_share", "Maker share of purchases"),
        (axes[1], "pre_share", "Pre-kickoff share of purchases"),
    ):
        for name, lab, color in zip(want, labels, [NAVY, "#4c78a8", RUST, GOLD, SLATE]):
            sub = s[s.group == name].set_index("period").reindex(["early", "middle", "late"])
            ax.plot(["Spring", "World Cup", "Autumn"], sub[col], marker="o", color=color, label=lab)
        ax.set_ylim(0, 1)
        ax.set_title(title)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    axes[0].legend(frameon=False, fontsize=8)
    fig.suptitle("The trading record is stable. The profit is not.", y=1.02)
    save(fig, "figure_09_style")


def fig_capital() -> None:
    c = pd.read_csv(V8 / "tables/table_capital_clocks.csv")
    c = c[(c["mode"] == "h4_g60") & (c.group.isin(["P001", "L001", "all_191"])) & c.period.notna()]
    fig, ax = plt.subplots(figsize=(8.2, 4.6))
    periods = ["early", "middle", "late"]
    plabels = ["Spring", "World Cup", "Autumn"]
    x = np.arange(len(periods))
    width = 0.25
    for i, (g, lab, col) in enumerate((("P001", "P001", NAVY), ("L001", "L001", RUST), ("all_191", "All 191", GOLD))):
        sub = c[c.group == g].set_index("period").reindex(periods)
        ax.bar(x + (i - 1) * width, sub.avg_sum / 1e6, width, label=lab, color=col)
    ax.set_xticks(x)
    ax.set_xticklabels(plabels)
    ax.set_ylabel("Average outstanding acquisition cost, $ million")
    ax.set_title("Outstanding cost peaks in the World Cup")
    ax.legend(frameon=False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    save(fig, "figure_10_capital")


def main() -> None:
    fig_transitions()
    fig_dollars()
    fig_frontier()
    fig_null()
    fig_two_nulls()
    fig_peer()
    fig_deciles()
    fig_three()
    fig_style()
    fig_capital()
    print("figures written", flush=True)


if __name__ == "__main__":
    main()
