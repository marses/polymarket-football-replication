"""Figures for the persistence, scale and specialisation report.

Reads the tables written by k_persistence_scale.py. Does not refit a screen.
"""

from __future__ import annotations

import json
from pathlib import Path

def _repo_root() -> Path:
    here = Path(__file__).resolve()
    for candidate in [here, *here.parents]:
        if (candidate / "REPLICATION_ROOT").exists():
            return candidate
    raise RuntimeError("REPLICATION_ROOT marker not found")


import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OUT = _repo_root() / "output/paper/persistence_scale"
DATA = OUT / "data"
FIG = OUT / "figures"


def save(fig, name: str) -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / f"{name}.png", dpi=160)
    fig.savefig(FIG / f"{name}.pdf")
    plt.close(fig)


def main() -> None:
    result = json.loads((DATA / "k_results.json").read_text())
    w = pd.read_parquet(DATA / "k_wallets.parquet")

    # Frontier
    f = result["frontier"]
    x = [r["min_fixtures_each_window"] for r in f]
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    ax.plot(x, [r["active_both"] for r in f], "o-", color="#4c566a", label="Active in both windows")
    ax.plot(x, [r["raw_both_positive"] for r in f], "o-", color="#2e7d32", label="Positive profit in both")
    ax.plot(x, [r["drop3_both_positive"] for r in f], "o-", color="#b85c38", label="Still positive after dropping three fixtures")
    ax.set_yscale("log")
    ax.set_xlabel("Minimum fixtures in January–May and in August–October")
    ax.set_ylabel("Wallets")
    ax.set_title("Activity and profitability frontier")
    ax.legend(frameon=False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    save(fig, "fig1_activity_frontier")

    # Scale: early profit and at least 10 fixtures
    pred = result["prediction"]
    order = [
        ("Under $10k", "early_profit_10_and_buy_under_10k"),
        ("$10k–$100k", "early_profit_10_and_buy_10k_to_100k"),
        ("$100k–$1m", "early_profit_10_and_buy_100k_to_1m"),
        ("$1m and above", "early_profit_10_and_buy_at_least_1m"),
    ]
    labels = [a for a, _ in order]
    def series(window, key):
        vals, lo, hi = [], [], []
        for _, name in order:
            a = pred[name][window]["active"]
            vals.append(a[key])
            ci = a["bp_ci" if key == "bp" else "fraction_positive_ci"]
            lo.append(ci[0])
            hi.append(ci[1])
        return np.array(vals), np.array(lo), np.array(hi)

    fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.4))
    xpos = np.arange(len(labels))
    for ax, key, title, scale in (
        (axes[0], "fraction_positive", "Share of active wallets with a later profit", 1),
        (axes[1], "bp", "Later profit per purchase dollar (basis points)", 1),
    ):
        for window, color, name, shift in (
            ("june_july", "#4c566a", "June–July", -0.15),
            ("august_october", "#b85c38", "August–October", 0.15),
        ):
            v, lo, hi = series(window, key)
            v, lo, hi = v * scale, lo * scale, hi * scale
            ax.errorbar(xpos + shift, v, yerr=[v - lo, hi - v], fmt="o", color=color, label=name, capsize=3)
        ax.axhline(0 if key == "bp" else 0.5, color="#d0d0d0", lw=1)
        ax.set_xticks(xpos)
        ax.set_xticklabels(labels, rotation=15)
        ax.set_title(title)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    axes[0].set_ylabel("Share of wallets")
    axes[0].set_ylim(0, 1)
    axes[1].set_ylabel("Basis points")
    axes[1].legend(frameon=False)
    fig.suptitle("Later results by January–May purchase notional", y=1.02)
    fig.tight_layout()
    save(fig, "fig2_persistence_by_scale")

    # Concentration of the May drop-three screen in autumn
    cohort = w[(w.early_fixtures.fillna(0) >= 50) & (w.early_drop3 > 0) & w.late_pnl.notna()].copy()
    pnl = np.sort(cohort.late_pnl.to_numpy())
    cum = np.cumsum(pnl)
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.4))
    pos = float(pnl[pnl > 0].sum())
    neg = float(pnl[pnl < 0].sum())
    axes[0].bar(["Sum of positive\nwallet results", "Sum of negative\nwallet results"], [pos / 1e6, neg / 1e6], color=["#2e7d32", "#b85c38"])
    axes[0].axhline(0, color="#333", lw=0.8)
    axes[0].set_ylabel("August–October profit ($ million)")
    axes[0].set_title("1,609 wallets from the May screen")
    axes[0].spines["top"].set_visible(False)
    axes[0].spines["right"].set_visible(False)
    axes[1].plot(np.arange(1, len(cum) + 1), cum / 1e6, color="#222")
    axes[1].axhline(0, color="#d0d0d0", lw=1)
    axes[1].axvline(10, color="#b85c38", lw=1, ls="--")
    axes[1].annotate("ten largest losses", (18, -2.4), fontsize=8, color="#b85c38")
    axes[1].set_xlabel("Wallets included, from the largest loss")
    axes[1].set_ylabel("Cumulative profit ($ million)")
    axes[1].set_title("Gains at the right recover the total to −$4.5 million")
    axes[1].spines["top"].set_visible(False)
    axes[1].spines["right"].set_visible(False)
    fig.tight_layout()
    save(fig, "fig3_concentration_of_later_results")

    # Specialisation
    spec = [
        ("Maker share ≥ 0.5", "early_profit_10_and_maker_share_at_least_0_5"),
        ("Maker share < 0.2", "early_profit_10_and_maker_share_below_0_2"),
        ("Pre-match ≥ 0.8", "early_profit_10_and_prematch_at_least_0_8"),
        ("Pre-match < 0.2", "early_profit_10_and_prematch_below_0_2"),
        ("One family ≥ 80%", "early_profit_10_and_top_family_at_least_0_8"),
        ("3+ competitions", "early_profit_10_and_three_or_more_competitions"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 4.6))
    names = [a for a, _ in spec]
    frac = [pred[n]["august_october"]["active"]["fraction_positive"] for _, n in spec]
    bp = [pred[n]["august_october"]["active"]["bp"] for _, n in spec]
    blo = [pred[n]["august_october"]["active"]["bp_ci"][0] for _, n in spec]
    bhi = [pred[n]["august_october"]["active"]["bp_ci"][1] for _, n in spec]
    y = np.arange(len(names))
    axes[0].barh(y, frac, color="#4c566a")
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(names)
    axes[0].set_xlim(0, 1)
    axes[0].set_xlabel("Share with a positive August–October result")
    axes[0].set_title("Wallet-level rate")
    bp = np.array(bp)
    axes[1].errorbar(bp, y, xerr=[bp - blo, np.array(bhi) - bp], fmt="o", color="#b85c38", capsize=3)
    axes[1].axvline(0, color="#d0d0d0", lw=1)
    axes[1].set_yticks(y)
    axes[1].set_yticklabels([])
    axes[1].set_xlabel("Profit per purchase dollar (basis points)")
    axes[1].set_title("Dollar-weighted result")
    for ax in axes:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    fig.suptitle("January–May style, among wallets already profitable over at least 10 fixtures", y=1.02)
    fig.tight_layout()
    save(fig, "fig4_specialisation")

    # Positive rate versus dollar return
    points = [
        ("≥10 early fixtures", "early_at_least_10_fixtures"),
        ("Early profit, <$10k", "early_profit_10_and_buy_under_10k"),
        ("Early profit, $100k–$1m", "early_profit_10_and_buy_100k_to_1m"),
        ("Early profit, ≥$1m", "early_profit_10_and_buy_at_least_1m"),
        ("Drop-three, ≥50", "early_drop3_positive_and_at_least_50"),
        ("Maker ≥ 0.5", "early_profit_10_and_maker_share_at_least_0_5"),
        ("Pre-match ≥ 0.8", "early_profit_10_and_prematch_at_least_0_8"),
        ("In-play", "early_profit_10_and_prematch_below_0_2"),
    ]
    offsets = {
        "≥10 early fixtures": (8, -14),
        "Early profit, <$10k": (8, 8),
        "Early profit, $100k–$1m": (-8, 12),
        "Early profit, ≥$1m": (8, 8),
        "Drop-three, ≥50": (-78, 12),
        "Maker ≥ 0.5": (8, -16),
        "Pre-match ≥ 0.8": (8, -14),
        "In-play": (-36, 10),
    }
    fig, ax = plt.subplots(figsize=(7.6, 5.2))
    for label, name in points:
        a = pred[name]["august_october"]["active"]
        x0 = a["fraction_positive"]
        y0 = a["bp"]
        ax.errorbar(
            x0, y0,
            xerr=[[x0 - a["fraction_positive_ci"][0]], [a["fraction_positive_ci"][1] - x0]],
            yerr=[[y0 - a["bp_ci"][0]], [a["bp_ci"][1] - y0]],
            fmt="o", color="#222", capsize=2,
        )
        ax.annotate(label, (x0, y0), textcoords="offset points", xytext=offsets[label], fontsize=8)
    ax.axhline(0, color="#d0d0d0", lw=1)
    ax.set_xlabel("Share of active wallets with a positive August–October result")
    ax.set_ylabel("August–October profit per purchase dollar (basis points)")
    ax.set_title("A high positive-wallet rate is not a positive dollar result")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    save(fig, "fig5_positive_rate_versus_dollars")

    # Compact tables for the report
    pd.DataFrame(result["eligibility"]["by_threshold"]).to_csv(DATA / "k_eligibility.csv", index=False)
    pd.DataFrame(result["frontier"]).to_csv(DATA / "k_frontier.csv", index=False)
    pd.DataFrame(result["drop3_harshness_in_the_early_window"]).to_csv(DATA / "k_drop3_harshness.csv", index=False)
    rows = []
    for name, block in pred.items():
        for window, s in block.items():
            a = s["active"]
            rows.append({
                "screen": name,
                "window": window,
                "selected": s["selected"],
                "inactive": s["inactive_in_evaluation_window"],
                "unresolved": s["traded_but_unresolved"],
                "active": a["wallets"],
                "buy": a["buy"],
                "pnl": a["pnl"],
                "bp": a["bp"],
                "bp_lo": a["bp_ci"][0],
                "bp_hi": a["bp_ci"][1],
                "fraction_positive": a["fraction_positive"],
                "fraction_lo": a["fraction_positive_ci"][0],
                "fraction_hi": a["fraction_positive_ci"][1],
                "median_pnl": a["median_pnl"],
            })
    pd.DataFrame(rows).to_csv(DATA / "k_prediction.csv", index=False)
    px = result["paradox_may_drop3_50_evaluated_in_autumn"]
    pd.DataFrame(px["largest_autumn_losses"] + px["largest_autumn_gains"]).to_csv(DATA / "k_paradox_tails.csv", index=False)
    print("figures written", FIG)


if __name__ == "__main__":
    main()
