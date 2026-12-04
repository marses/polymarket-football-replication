"""Reconcile the six-account headlines and write the market-coverage table."""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import DATA, HALF, OFF, ORDER, OUT, SIX, TABLES, WC, ensure  # noqa: E402

EXPECTED = {
    "P001": {"purchases": 75351850.98538539, "pnl": 896894.573630607, "median_share": 0.9693877551020409,
             "weighted_share": 0.7710083148781608, "top5": 629978.8628534565, "peak": 2475901.902953193},
    "P002": {"purchases": 1423482.1504034835, "pnl": -16835.03057348349, "peak": 86042.65992523763},
    "L001": {"purchases": 382893335.6153752, "pnl": 10251164.990053752, "fee": 2273314.930997855,
             "top5_net": 0.8797427408496895, "peak": 18840850.364888985},
    "A153": {"purchases": 38420777.05512117, "pnl": 70325.61615983825, "half": 30718.280, "peak": 2375317.5879842406},
    "A077": {"purchases": 4943746.695647006, "pnl": 8576.178524993204, "wins": 52, "losses": 1},
    "A059": {"purchases": 23647665.323008165, "pnl": 301778.67989383166, "exact": 0.6500602702297059},
}


def close(a, b, tol=1.0):
    return abs(float(a) - float(b)) <= tol


def main() -> None:
    ensure()
    results = pd.read_parquet(SIX / "account_fixture_results.parquet")
    table = pd.read_csv(SIX.parent / "final_world_cup_closeout" / "account_by_account_final.csv")
    # The closeout table is the published six-account ledger. Match the match file to it.
    problems = []
    for account, part in results.groupby("account"):
        row = table.loc[table.account.eq(account)].iloc[0]
        pairs = {
            "purchases": part.buy_cost.sum(),
            "pnl": part.actual_pnl_before_fees.sum(),
            "wins": int((part.actual_pnl_before_fees > 0).sum()),
            "losses": int((part.actual_pnl_before_fees < 0).sum()),
            "median_share": part.grid_positive_share_unweighted.median(),
            "fee": part.modelled_taker_fee.sum(),
            "half": part.half_pnl_before_fees.sum(),
        }
        for key, value in pairs.items():
            published = row[{"purchases": "purchases", "pnl": "before_fee_profit", "wins": "profitable_matches",
                             "losses": "losing_matches", "median_share": "median_positive_state_share",
                             "fee": "modelled_taker_fee", "half": "before_fee_profit"}.get(key, key)] if False else None
        # Direct comparisons.
        checks = [
            ("purchases", part.buy_cost.sum(), row.purchases, 1),
            ("pnl", part.actual_pnl_before_fees.sum(), row.before_fee_profit, 1),
            ("wins", (part.actual_pnl_before_fees > 0).sum(), row.profitable_matches, 0),
            ("losses", (part.actual_pnl_before_fees < 0).sum(), row.losing_matches, 0),
            ("median_share", part.grid_positive_share_unweighted.median(), row.median_positive_state_share, 1e-9),
            ("weighted_share", (part.grid_positive_share_unweighted * part.buy_cost).sum() / part.buy_cost.sum(),
             row.purchase_weighted_positive_state_share, 1e-9),
            ("fee", part.modelled_taker_fee.sum(), row.modelled_taker_fee, 1),
            ("half", part.half_pnl_before_fees.sum(), None, 1),
        ]
        for name, got, want, tol in checks:
            if want is None:
                continue
            if abs(float(got) - float(want)) > tol:
                problems.append({"account": account, "field": name, "match_file": float(got), "published": float(want)})
    capital = pd.read_csv(SIX / "capital_summary.csv")
    for account in ORDER:
        got = float(capital.loc[capital.account.eq(account) & capital.clock.eq("paper"), "peak"].iloc[0])
        want = float(table.loc[table.account.eq(account), "peak_outstanding_acquisition_cost"].iloc[0])
        if abs(got - want) > 1:
            problems.append({"account": account, "field": "peak", "match_file": got, "published": want})
        avg_got = float(capital.loc[capital.account.eq(account) & capital.clock.eq("paper"), "average"].iloc[0])
        avg_want = float(table.loc[table.account.eq(account), "average_outstanding_acquisition_cost"].iloc[0])
        if abs(avg_got - avg_want) > 1:
            problems.append({"account": account, "field": "average", "match_file": avg_got, "published": avg_want})
    # Distinct-payoff median for P001 from the closeout table file.
    distinct = pd.read_csv(SIX.parent / "final_world_cup_closeout" / "tables" / "distinct_payoff_values.csv")
    p001_distinct = float(distinct.loc[distinct.account.eq("P001"), "median_unique_vector_positive_share"].iloc[0])
    (DATA / "six_reconcile.json").write_text(json.dumps({
        "problems": problems,
        "p001_distinct_payoff_positive_share": p001_distinct,
        "match_rows": int(len(results)),
        "grid_gap": float(results.grid_minus_ft_pnl.abs().max()),
    }, indent=2))

    rows = []
    for account, part in results.groupby("account"):
        wins = part.loc[part.actual_pnl_before_fees > 0, "actual_pnl_before_fees"].sort_values(ascending=False)
        losses = part.loc[part.actual_pnl_before_fees < 0, "actual_pnl_before_fees"]
        net = float(part.actual_pnl_before_fees.sum())
        rec = {
            "account": account,
            "before_fee_pnl": net,
            "purchases": float(part.buy_cost.sum()),
            "median_match_pnl": float(part.actual_pnl_before_fees.median()),
            "positive_matches": int(len(wins)),
            "negative_matches": int(len(losses)),
            "best_match": float(part.actual_pnl_before_fees.max()),
            "worst_match": float(part.actual_pnl_before_fees.min()),
            "gross_wins": float(wins.sum()) if len(wins) else 0.0,
            "gross_losses": float(losses.sum()) if len(losses) else 0.0,
            "group_pnl": float(part.loc[~part.knockout, "actual_pnl_before_fees"].sum()),
            "knockout_pnl": float(part.loc[part.knockout, "actual_pnl_before_fees"].sum()),
        }
        for n in (1, 3, 5, 10):
            top = float(wins.head(n).sum()) if len(wins) else 0.0
            rec[f"top_{n}_wins"] = top
            rec[f"net_excluding_top_{n}_wins"] = net - top
            rec[f"top_{n}_share_of_net"] = top / net if net else None
            rec[f"top_{n}_share_of_gross_wins"] = top / rec["gross_wins"] if rec["gross_wins"] else None
        rows.append(rec)
    conc = pd.DataFrame(rows)
    conc.to_csv(OUT / "profit_concentration.csv", index=False)
    conc.to_csv(TABLES / "profit_concentration.csv", index=False)

    # Coverage.
    family_conditions = Counter()
    family_fixtures = Counter()
    for line in (WC / "score_states.jsonl").read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        seen = set()
        for market in row["markets"]:
            family_conditions[market["family"]] += 1
            seen.add(market["family"])
        for family in seen:
            family_fixtures[family] += 1
    fill_names = {path.stem for path in (WC / "fills").glob("*.parquet")}
    six_families = set()
    fam_cash = pd.read_csv(SIX / "tables" / "family_cash.csv")
    traded = fam_cash.groupby("family").buy.sum()
    coverage = []
    for family in sorted(set(family_conditions) | set(HALF) | set(OFF)):
        n_cond = int(family_conditions[family])
        if family in FULL_from():
            payoff = "regulation-score grid"
        elif family in HALF:
            payoff = "not on the final-score grid; cash settlement only"
        elif family in OFF:
            payoff = "needs extra time, penalties or advancement; not invented"
        else:
            payoff = "not classified"
        fills_present = "moneyline files" if family == "moneyline" else (
            "population fill files" if "both_teams_to_score" in family and family == "both_teams_to_score" else (
                "no fill file in the deep archive" if family in OFF else "deep-archive fill files"
            )
        )
        coverage.append({
            "family": family,
            "conditions_in_score_file": n_cond,
            "fixtures_listed": int(family_fixtures[family]),
            "fills_for_the_six": "yes" if traded.get(family, 0) > 0 else "no purchases by the six",
            "six_purchase_notional": float(traded.get(family, 0)),
            "where_fills_live": fills_present,
            "settlement_rule_in_score_file": "yes" if n_cond else "no",
            "counterfactual_payoff": payoff,
        })
    pd.DataFrame(coverage).to_csv(OUT / "market_coverage.csv", index=False)
    pd.DataFrame(coverage).to_csv(TABLES / "market_coverage.csv", index=False)
    print("reconcile problems", len(problems))
    for item in problems:
        print(item)
    print("p001 distinct", round(p001_distinct, 3))
    print(conc.loc[conc.account.eq("L001"), ["top_5_wins", "top_5_share_of_net", "top_5_share_of_gross_wins", "net_excluding_top_5_wins"]].to_string(index=False))


def FULL_from():
    return {
        "moneyline", "totals", "spreads", "both_teams_to_score",
        "soccer_team_totals", "soccer_exact_score",
    }


if __name__ == "__main__":
    main()
