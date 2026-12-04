"""Stage splits, the original twenty, family ablation, and capital clocks."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import DATA, OUT, TABLES, ensure  # noqa: E402


def integrate(part: pd.DataFrame) -> dict:
    if part.empty:
        return {"peak": 0.0, "average": 0.0, "hours": 0.0}
    part = part.sort_values("timestamp")
    times = part.timestamp.to_numpy()
    deltas = part.delta.to_numpy()
    order = np.argsort(times, kind="mergesort")
    times, deltas = times[order], deltas[order]
    change = np.flatnonzero(np.diff(times)) + 1
    starts = np.r_[0, change]
    t = times[starts]
    d = np.add.reduceat(deltas, starts)
    level = 0.0
    peak = 0.0
    area = 0.0
    for i, (ts, delta) in enumerate(zip(t, d)):
        level += delta
        if level > peak:
            peak = level
        if i + 1 < len(t):
            dt = float(t[i + 1] - ts)
            if level > 0 and dt > 0:
                area += level * dt
    span = float(t[-1] - t[0]) if len(t) > 1 else 0.0
    return {"peak": float(peak), "average": float(area / span) if span else 0.0, "hours": span / 3600}


def main() -> None:
    ensure()
    s = pd.read_parquet(OUT / "account_fixture_results.parquet")
    ab = pd.read_csv(OUT / "family_ablation.csv")
    fam = pd.read_csv(TABLES / "family_cash.csv")
    events = pd.read_parquet(DATA / "capital_events.parquet")

    def pack(part: pd.DataFrame) -> dict:
        cost = part.grid_net_cost
        return {
            "fixtures": int(len(part)),
            "purchases": float(part.buy_cost.sum()),
            "actual_pnl_before_fees": float(part.actual_pnl_before_fees.sum()),
            "ft_pnl_before_fees": float(part.ft_pnl_before_fees.sum()),
            "half_pnl_before_fees": float(part.half_pnl_before_fees.sum()),
            "modelled_taker_fee": float(part.modelled_taker_fee.sum()),
            "median_positive_share": float(part.grid_positive_share_unweighted.median()) if len(part) else None,
            "p25_positive_share": float(part.grid_positive_share_unweighted.quantile(0.25)) if len(part) else None,
            "p75_positive_share": float(part.grid_positive_share_unweighted.quantile(0.75)) if len(part) else None,
            "median_worst": float(part.grid_worst.median()) if len(part) else None,
            "median_best": float(part.grid_best.median()) if len(part) else None,
            "median_worst_over_cost": float(part.grid_worst_over_cost.median()) if part.grid_worst_over_cost.notna().any() else None,
            "p25_worst_over_cost": float(part.grid_worst_over_cost.quantile(0.25)) if part.grid_worst_over_cost.notna().any() else None,
            "p75_worst_over_cost": float(part.grid_worst_over_cost.quantile(0.75)) if part.grid_worst_over_cost.notna().any() else None,
            "median_taker_buy_share": float(part.taker_buy_share.median()) if len(part) else None,
            "purchase_weighted_positive_share": float(np.average(part.grid_positive_share_unweighted, weights=part.buy_cost.clip(lower=0))) if part.buy_cost.sum() else None,
        }

    rows = []
    for account, part in s.groupby("account"):
        for label, sub in (
            ("full", part),
            ("group", part.loc[~part.knockout]),
            ("knockout", part.loc[part.knockout]),
            ("original_twenty", part.loc[part.in_original_twenty]),
            ("outside_original_twenty", part.loc[~part.in_original_twenty]),
        ):
            rows.append({"account": account, "slice": label, **pack(sub)})
    pd.DataFrame(rows).to_csv(TABLES / "account_slices.csv", index=False)

    stage = []
    for (account, knockout), part in s.groupby(["account", "knockout"]):
        stage.append({"account": account, "stage_group": "knockout" if knockout else "group", **pack(part)})
    pd.DataFrame(stage).to_csv(OUT / "group_vs_knockout.csv", index=False)

    compare = []
    for account, part in s.groupby("account"):
        a = pack(part.loc[part.in_original_twenty])
        b = pack(part)
        compare.append({
            "account": account,
            "original20_fixtures": a["fixtures"],
            "full_fixtures": b["fixtures"],
            "original20_purchases": a["purchases"],
            "full_purchases": b["purchases"],
            "original20_pnl_before_fees": a["actual_pnl_before_fees"],
            "full_pnl_before_fees": b["actual_pnl_before_fees"],
            "original20_share_of_pnl": a["actual_pnl_before_fees"] / b["actual_pnl_before_fees"] if b["actual_pnl_before_fees"] else None,
            "original20_share_of_purchases": a["purchases"] / b["purchases"] if b["purchases"] else None,
            "original20_median_positive_share": a["median_positive_share"],
            "full_median_positive_share": b["median_positive_share"],
            "original20_median_worst_over_cost": a["median_worst_over_cost"],
            "full_median_worst_over_cost": b["median_worst_over_cost"],
            "original20_median_taker_share": a["median_taker_buy_share"],
            "full_median_taker_share": b["median_taker_buy_share"],
        })
    pd.DataFrame(compare).to_csv(OUT / "original20_vs_full.csv", index=False)

    versions = ["moneyline", "moneyline_totals", "moneyline_spreads", "moneyline_btts_team", "moneyline_exact", "complete",
                "without_totals", "without_spreads", "without_soccer_exact_score", "without_both_teams_to_score", "without_soccer_team_totals"]
    ab = ab.loc[ab.version.isin(versions)]
    med = ab.groupby(["account", "version"])[["positive_share_unweighted", "worst", "worst_over_cost"]].median().reset_index()
    med.to_csv(TABLES / "ablation_medians.csv", index=False)

    buy = fam.groupby(["account", "family"]).buy.sum().reset_index()
    buy["share"] = buy.buy / buy.groupby("account").buy.transform("sum")
    buy.to_csv(TABLES / "family_buy_shares.csv", index=False)
    fam.groupby(["account", "stage", "family"]).buy.sum().reset_index().to_csv(TABLES / "family_buy_by_stage.csv", index=False)

    # Representative fixture: closest to the account median purchase, earlier day wins a tie.
    reps = []
    for account, part in s.groupby("account"):
        med_buy = float(part.buy_cost.median())
        part = part.assign(distance=(part.buy_cost - med_buy).abs())
        choice = part.sort_values(["distance", "day"]).iloc[0]
        reps.append({"account": account, "fixture": choice.fixture, "buy_cost": float(choice.buy_cost),
                     "median_buy": med_buy, "stage": choice.stage, "check_score": choice.check_score,
                     "positive_share": float(choice.grid_positive_share_unweighted),
                     "worst_over_cost": None if pd.isna(choice.grid_worst_over_cost) else float(choice.grid_worst_over_cost)})
    pd.DataFrame(reps).to_csv(TABLES / "representative_fixtures.csv", index=False)

    capital = []
    for account, part in events.groupby("account"):
        for clock in ("paper", "finished"):
            sub = part.loc[part.clock.eq(clock)]
            stats = integrate(sub)
            # Family balances at the peak, on the paper clock only once.
            capital.append({"account": account, "clock": clock, **stats})
    pd.DataFrame(capital).to_csv(TABLES / "capital_summary.csv", index=False)
    pd.DataFrame(capital).to_csv(OUT / "capital_summary.csv", index=False)
    print(pd.DataFrame(compare).round(3).to_string(index=False))
    print(pd.DataFrame(capital).round(0).to_string(index=False))
    print(pd.DataFrame(reps).to_string(index=False))


if __name__ == "__main__":
    main()
