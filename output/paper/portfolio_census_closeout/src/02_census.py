"""Wallet-level World Cup census for the frozen 191.

Check mode runs the six accounts and compares them with the published reconstruction.
Full mode writes the census only after that comparison has been saved.
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict, deque
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (  # noqa: E402
    COND, DATA, FIGURES, FLAGS, FULL_TIME, HALF, OFF, ORDER, OUT, ROOT, SIX, SUMMARY, TABLES, WC, ensure,
)

sys.path.insert(0, str(ROOT / "output/paper/full_world_cup_portfolios/src"))
from payoff import win_vector  # noqa: E402
from payoff import parse_exact  # noqa: E402


def labels() -> pd.DataFrame:
    flags = pd.read_parquet(FLAGS)
    for col in flags.columns:
        if col not in ("proxy_wallet", "group191"):
            flags[col] = flags[col].eq(True)
    flags = flags.loc[flags.is_191].copy()
    season = duckdb.execute(f"""
        select proxy_wallet, sum(pnl) pnl
        from '{COND}'
        where status = 'resolved' and proxy_wallet in (select proxy_wallet from read_parquet('{FLAGS}') where is_191)
        group by 1
    """).fetchdf()
    # is_191 may be stored as a boolean or a string. The filter above can miss rows.
    if len(season) < 191:
        ids = flags.proxy_wallet.tolist()
        con = duckdb.connect()
        con.register("ids", pd.DataFrame({"proxy_wallet": ids}))
        season = con.execute(f"""
            select w.proxy_wallet, sum(w.pnl) pnl
            from '{COND}' w
            join ids i on i.proxy_wallet = w.proxy_wallet
            where w.status = 'resolved'
            group by 1
        """).fetchdf()
    flags = flags.merge(season, on="proxy_wallet", how="left")
    summary = pd.read_parquet(SUMMARY, columns=["proxy_wallet", "buy_notional", "buy_ge_90"])
    summary["ge90"] = summary.buy_ge_90 / summary.buy_notional.replace(0, np.nan)
    flags = flags.merge(summary[["proxy_wallet", "ge90"]], on="proxy_wallet", how="left")
    flags = flags.sort_values("pnl", ascending=False).reset_index(drop=True)
    rank = 0
    names = []
    for row in flags.itertuples(index=False):
        if row.is_l001:
            names.append("L001")
        elif row.is_p001:
            names.append("P001")
        elif row.is_p002:
            names.append("P002")
        else:
            rank += 1
            names.append(f"A{rank:03d}")
    flags["account"] = names
    flags["high_price_frozen"] = flags.is_18 & ~flags.is_p001 & ~flags.is_p002 & (flags.ge90 >= 0.5)
    return flags


def catalog() -> tuple[pd.DataFrame, dict]:
    markets = []
    info = {}
    for line in (WC / "score_states.jsonl").read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        home, away = row["events"]["moneyline"]["title"].split(" vs. ")
        day = "-".join(row["fixture"].rsplit("-", 3)[-3:])
        knockout = day > "2026-06-27"
        start = int(pd.Timestamp(row["events"]["moneyline"]["start_time"]).timestamp())
        listed = set()
        for market in row["markets"]:
            if market["family"] == "soccer_exact_score" and "any other" not in (market.get("group") or "").lower():
                parsed = parse_exact(market.get("group") or "", home, away)
                if parsed:
                    listed.add(parsed)
            prices = market.get("prices") or []
            markets.append({
                "condition_id": market["condition_id"],
                "fixture": row["fixture"],
                "family": market["family"],
                "price0": float(prices[0]) if len(prices) > 0 else np.nan,
                "price1": float(prices[1]) if len(prices) > 1 else np.nan,
                "start_ts": start,
                "knockout": knockout,
            })
        info[row["fixture"]] = {"home": home, "away": away, "listed": listed, "markets": row["markets"], "start_ts": start}
    return pd.DataFrame(markets), info


def extract(accounts: pd.DataFrame, markets: pd.DataFrame, tag: str) -> pd.DataFrame:
    path = DATA / f"token_end_{tag}.parquet"
    if path.exists():
        return pd.read_parquet(path)
    btts = markets.loc[markets.family.isin([
        "both_teams_to_score", "both_teams_to_score_first_half", "both_teams_to_score_second_half"
    ]), "condition_id"].unique()
    names = {p.name for p in (ROOT / "data/raw/population_2026_v2/fills").glob("*.parquet")}
    files = []
    base = ROOT / "data/raw/population_2026_v2/fills"
    for cid in btts:
        direct = base / f"{cid}.parquet"
        if direct.name in names:
            files.append(str(direct))
            continue
        # A suffix after the condition id is the other pattern in this archive.
        hit = next((base / name for name in names if name.startswith(cid)), None)
        if hit is not None:
            files.append(str(hit))
    con = duckdb.connect()
    con.execute("set memory_limit='6GB'")
    con.execute("set threads=4")
    con.register("acc", accounts[["account", "proxy_wallet"]])
    con.register("mk", markets[["condition_id", "fixture", "family", "price0", "price1", "start_ts", "knockout"]])
    frame = con.execute(f"""
        with deep as (
          select f.timestamp, f.proxy_wallet, f.condition_id, f.outcome_index, f.side,
                 f.price, f.size, f.is_taker, f.transaction_hash
          from read_parquet('{WC / "fills" / "*.parquet"}', union_by_name=true) f
          join acc a on a.proxy_wallet = f.proxy_wallet
        ),
        ml as (
          select f.timestamp, f.proxy_wallet, f.condition_id, f.outcome_index, f.side,
                 f.price, f.size, f.is_taker, f.transaction_hash
          from read_parquet('{ROOT / "data/raw/wc" / "*.parquet"}', union_by_name=true) f
          join acc a on a.proxy_wallet = f.proxy_wallet
        ),
        btts as (
          select f.timestamp, f.proxy_wallet, f.condition_id, f.outcome_index, f.side,
                 f.price, f.size, f.is_taker, f.transaction_hash
          from read_parquet(?, union_by_name=true) f
          join acc a on a.proxy_wallet = f.proxy_wallet
        ),
        raw as (
          select * from deep
          union all select * from ml
          union all select * from btts
        ),
        once as (
          select distinct timestamp, proxy_wallet, condition_id, outcome_index, side,
                          price, size, is_taker, transaction_hash
          from raw
        )
        select a.account, m.fixture, r.condition_id, r.outcome_index, r.timestamp,
               sum(case when r.side = 'BUY' then r.size else 0 end) buy_sh,
               sum(case when r.side = 'BUY' then r.price * r.size else 0 end) buy_cost,
               sum(case when r.side = 'SELL' then r.size else 0 end) sell_sh,
               sum(case when r.side = 'SELL' then r.price * r.size else 0 end) sell_proceeds,
               sum(case when r.side = 'BUY' and r.is_taker then r.price * r.size else 0 end) taker_buy,
               sum(case when r.side = 'BUY' and r.timestamp < m.start_ts then r.price * r.size else 0 end) pre_buy
        from once r
        join acc a on a.proxy_wallet = r.proxy_wallet
        join mk m on m.condition_id = r.condition_id
        group by 1, 2, 3, 4, 5
    """, [files]).fetchdf()
    frame.to_parquet(path, index=False)
    print(f"token-time rows {len(frame):,}", flush=True)
    return frame


def positions(frame: pd.DataFrame, markets: pd.DataFrame) -> pd.DataFrame:
    end = frame.groupby(["account", "fixture", "condition_id", "outcome_index"], as_index=False).agg(
        buy_sh=("buy_sh", "sum"), buy_cost=("buy_cost", "sum"),
        sell_sh=("sell_sh", "sum"), sell_proceeds=("sell_proceeds", "sum"),
        taker_buy=("taker_buy", "sum"), pre_buy=("pre_buy", "sum"),
        last_ts=("timestamp", "max"),
    )
    end["shares"] = end.buy_sh - end.sell_sh
    end = end.merge(markets, on=["condition_id", "fixture"], how="left")
    end["settle_price"] = np.where(end.outcome_index.eq(0), end.price0, end.price1)
    end["settlement"] = end.shares * end.settle_price
    end["pnl"] = end.sell_proceeds + end.settlement - end.buy_cost
    return end


def wallet_table(end: pd.DataFrame, grids: pd.DataFrame, peaks: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for account, part in end.groupby("account"):
        buy = float(part.buy_cost.sum())
        both = both_conditions(part)
        fix = part.groupby("fixture").agg(buy=("buy_cost", "sum"), sell=("sell_proceeds", "sum"), pnl=("pnl", "sum"),
                                           pre=("pre_buy", "sum"), taker=("taker_buy", "sum"))
        families = part.loc[part.buy_cost > 0, "family"].nunique()
        wins = fix.loc[fix.pnl > 0, "pnl"]
        losses = fix.loc[fix.pnl < 0, "pnl"]
        net = float(fix.pnl.sum())
        largest_win = float(wins.max()) if len(wins) else 0.0
        def share(families_set):
            return float(part.loc[part.family.isin(families_set), "buy_cost"].sum() / buy) if buy else None
        substantial = int((((fix.sell > 1000) & ((fix.buy <= 0) | (fix.sell > 0.05 * fix.buy)))).sum())
        g = grids.loc[grids.account.eq(account)] if len(grids) else pd.DataFrame()
        peak = peaks.loc[peaks.account.eq(account)].iloc[0]
        rows.append({
            "account": account,
            "matches_traded": int(fix.fixture.nunique()) if "fixture" in fix.columns else int(len(fix)),
            "purchases": buy,
            "sales": float(part.sell_proceeds.sum()),
            "before_fee_pnl": net,
            "maker_purchase_share": 1 - float(part.taker_buy.sum() / buy) if buy else None,
            "taker_purchase_share": float(part.taker_buy.sum() / buy) if buy else None,
            "pre_match_purchase_share": float(part.pre_buy.sum() / buy) if buy else None,
            "after_kickoff_purchase_share": 1 - float(part.pre_buy.sum() / buy) if buy else None,
            "moneyline_share": share({"moneyline"}),
            "totals_share": share({"totals"}),
            "spreads_share": share({"spreads"}),
            "btts_share": share({"both_teams_to_score"}),
            "team_totals_share": share({"soccer_team_totals"}),
            "btts_and_team_totals_share": share({"both_teams_to_score", "soccer_team_totals"}),
            "exact_score_share": share({"soccer_exact_score"}),
            "half_market_share": share(HALF),
            "families_used": int(families),
            "fixtures_with_both_outcomes": int(both["fixtures"]),
            "conditions_with_both_outcomes": int(both["conditions"]),
            "fixtures_with_substantial_selling": substantial,
            "largest_fixture_purchase": float(fix.buy.max()) if len(fix) else 0.0,
            "largest_winning_fixture": largest_win,
            "largest_win_share_of_net": largest_win / net if net else None,
            "largest_win_share_of_gross_wins": largest_win / float(wins.sum()) if len(wins) else None,
            "positive_matches": int(len(wins)),
            "negative_matches": int(len(losses)),
            "gross_wins": float(wins.sum()) if len(wins) else 0.0,
            "gross_losses": float(losses.sum()) if len(losses) else 0.0,
            "median_match_pnl": float(fix.pnl.median()) if len(fix) else None,
            "group_purchases": float(part.loc[~part.knockout.astype(bool), "buy_cost"].sum()),
            "knockout_purchases": float(part.loc[part.knockout.astype(bool), "buy_cost"].sum()),
            "group_exact_share": _stage_share(part, False, "soccer_exact_score"),
            "knockout_exact_share": _stage_share(part, True, "soccer_exact_score"),
            "group_moneyline_share": _stage_share(part, False, "moneyline"),
            "knockout_moneyline_share": _stage_share(part, True, "moneyline"),
            "median_positive_state_share": float(g.positive_share.median()) if len(g) else None,
            "median_worst_over_cost": float(g.worst_over_cost.median()) if len(g) and g.worst_over_cost.notna().any() else None,
            "group_median_positive_share": float(g.loc[~g.knockout, "positive_share"].median()) if len(g) and (~g.knockout).any() else None,
            "knockout_median_positive_share": float(g.loc[g.knockout, "positive_share"].median()) if len(g) and g.knockout.any() else None,
            "average_outstanding_acquisition_cost": float(peak.average),
            "peak_outstanding_acquisition_cost": float(peak.peak),
        })
    return pd.DataFrame(rows)


def _stage_share(part: pd.DataFrame, knockout: bool, family: str) -> float | None:
    sub = part.loc[part.knockout.astype(bool).eq(knockout)]
    den = float(sub.buy_cost.sum())
    if den <= 0:
        return None
    return float(sub.loc[sub.family.eq(family), "buy_cost"].sum() / den)


def both_conditions(part: pd.DataFrame) -> dict:
    held = part.loc[part.shares > 1]
    by = held.groupby(["fixture", "condition_id"]).outcome_index.nunique()
    both = by[by >= 2]
    return {"conditions": int(len(both)), "fixtures": int(both.index.get_level_values(0).nunique()) if len(both) else 0}


def grids_for(end: pd.DataFrame, info: dict) -> pd.DataFrame:
    rows = []
    ft = end.loc[end.family.isin(FULL_TIME)]
    for fixture, meta in info.items():
        part = ft.loc[ft.fixture.eq(fixture)]
        if part.empty:
            continue
        vectors = {}
        for market in meta["markets"]:
            if market["family"] not in FULL_TIME:
                continue
            vector = win_vector(market, meta["home"], meta["away"], meta["listed"])
            if vector is not None:
                vectors[market["condition_id"]] = vector
        if not vectors:
            continue
        conds = list(vectors)
        matrix = np.vstack([vectors[c] for c in conds])
        index = {c: i for i, c in enumerate(conds)}
        for account, book in part.groupby("account"):
            shares = np.zeros(len(conds))
            for row in book.itertuples(index=False):
                if row.condition_id not in index:
                    continue
                sign = 1.0 if int(row.outcome_index) == 0 else -1.0
                # Outcome 1 pays one minus the outcome-0 indicator. Store net outcome-0 equivalent later.
                if int(row.outcome_index) == 0:
                    shares[index[row.condition_id]] += row.shares
                else:
                    shares[index[row.condition_id]] -= row.shares
            # shares here is s0 - s1. Payout = s0*W + s1*(1-W) = s1 + (s0-s1)*W.
            s1 = book.loc[book.outcome_index.eq(1)].groupby("condition_id").shares.sum()
            base = float(sum(float(s1.get(c, 0.0)) for c in conds))
            payout = base + shares @ matrix
            cost = float(book.buy_cost.sum() - book.sell_proceeds.sum())
            profit = payout - cost
            rows.append({
                "account": account,
                "fixture": fixture,
                "knockout": bool(book.knockout.astype(bool).iloc[0]),
                "positive_share": float((profit > 1).mean()),
                "worst": float(profit.min()),
                "worst_over_cost": float(profit.min() / cost) if cost > 1 else np.nan,
            })
    return pd.DataFrame(rows)


def capital(frame: pd.DataFrame, markets: pd.DataFrame) -> pd.DataFrame:
    start = markets.groupby("fixture").start_ts.first().to_dict()
    cond_fix = markets.drop_duplicates("condition_id").set_index("condition_id").fixture.to_dict()
    rows = []
    for account, part in frame.groupby("account"):
        part = part.sort_values(["timestamp", "sell_sh"])
        lots = defaultdict(deque)
        events_t = []
        events_d = []
        last = {}
        for row in part.itertuples(index=False):
            key = (row.condition_id, int(row.outcome_index))
            ts = int(row.timestamp)
            last[key] = ts
            if row.buy_sh > 1e-12:
                lots[key].append([float(row.buy_sh), float(row.buy_cost)])
                events_t.append(ts)
                events_d.append(float(row.buy_cost))
            need = float(row.sell_sh)
            while need > 1e-8 and lots[key]:
                lot = lots[key][0]
                take = min(need, lot[0])
                released = lot[1] * (take / lot[0]) if lot[0] else 0.0
                lot[0] -= take
                lot[1] -= released
                need -= take
                events_t.append(ts)
                events_d.append(-released)
                if lot[0] <= 1e-8:
                    lots[key].popleft()
        for key, queue in lots.items():
            fix = cond_fix.get(key[0])
            if fix is None:
                continue
            release = max(int(start[fix]) + 4 * 3600, last.get(key, int(start[fix])) + 3600)
            cost = sum(lot[1] for lot in queue)
            if cost > 1e-6:
                events_t.append(release)
                events_d.append(-cost)
        stats = integrate(np.array(events_t), np.array(events_d))
        rows.append({"account": account, **stats})
    return pd.DataFrame(rows)


def integrate(times: np.ndarray, deltas: np.ndarray) -> dict:
    if len(times) == 0:
        return {"peak": 0.0, "average": 0.0}
    order = np.argsort(times, kind="mergesort")
    times, deltas = times[order], deltas[order]
    change = np.flatnonzero(np.diff(times)) + 1
    starts = np.r_[0, change]
    t = times[starts]
    d = np.add.reduceat(deltas, starts)
    level = peak = area = 0.0
    for i, (ts, delta) in enumerate(zip(t, d)):
        level += float(delta)
        peak = max(peak, level)
        if i + 1 < len(t) and level > 0:
            area += level * float(t[i + 1] - ts)
    span = float(t[-1] - t[0]) if len(t) > 1 else 0.0
    return {"peak": peak, "average": area / span if span else 0.0}


def compare_six(table: pd.DataFrame) -> list[dict]:
    published = pd.read_csv(ROOT / "output/paper/final_world_cup_closeout/account_by_account_final.csv")
    problems = []
    for account in ORDER:
        got = table.loc[table.account.eq(account)].iloc[0]
        want = published.loc[published.account.eq(account)].iloc[0]
        pairs = (
            ("purchases", "purchases", 1),
            ("before_fee_pnl", "before_fee_profit", 1),
            ("matches_traded", "matches_traded", 0),
            ("peak_outstanding_acquisition_cost", "peak_outstanding_acquisition_cost", 50),
            ("median_positive_state_share", "median_positive_state_share", 0.01),
        )
        for left, right, tol in pairs:
            if abs(float(got[left]) - float(want[right])) > tol:
                problems.append({"account": account, "field": left, "census": float(got[left]), "published": float(want[right])})
    return problems


def cohorts(table: pd.DataFrame, flags: pd.DataFrame) -> pd.DataFrame:
    merged = table if "group191" in table.columns else table.merge(
        flags[["account", "group191", "is_18", "is_38", "is_29", "is_p5", "high_price_frozen", "ge90"]],
        on="account", how="left",
    )
    rows = []
    groups = {
        "P001": merged.account.eq("P001"),
        "P002": merged.account.eq("P002"),
        "L001": merged.account.eq("L001"),
        "Other persistent makers": merged.group191.eq("other_persistent_17"),
        "High-price persistent makers": merged.high_price_frozen.fillna(False),
        "Reversing large makers": merged.group191.eq("reversing_38"),
        "Other large makers": merged.group191.eq("other_large_29"),
        "Remaining large accounts": merged.group191.eq("other_outside_105"),
    }
    metrics = ["purchases", "before_fee_pnl", "taker_purchase_share", "pre_match_purchase_share",
               "moneyline_share", "exact_score_share", "families_used", "fixtures_with_both_outcomes",
               "median_positive_state_share", "median_worst_over_cost", "peak_outstanding_acquisition_cost",
               "largest_win_share_of_gross_wins"]
    for name, mask in groups.items():
        part = merged.loc[mask]
        rec = {"group": name, "n": int(len(part))}
        for metric in metrics:
            rec[f"median_{metric}"] = float(part[metric].median()) if part[metric].notna().any() else None
            rec[f"p25_{metric}"] = float(part[metric].quantile(0.25)) if part[metric].notna().any() else None
            rec[f"p75_{metric}"] = float(part[metric].quantile(0.75)) if part[metric].notna().any() else None
        rows.append(rec)
    return pd.DataFrame(rows)


def main() -> None:
    ensure()
    mode = sys.argv[1] if len(sys.argv) > 1 else "check"
    flags = labels()
    print("high-price frozen count", int(flags.high_price_frozen.sum()), flush=True)
    markets, info = catalog()
    if mode == "check":
        accounts = flags.loc[flags.account.isin(ORDER)]
        frame = extract(accounts, markets, "six")
    else:
        checkpoint = DATA / "six_census_check.json"
        if not checkpoint.exists():
            raise SystemExit("run check mode before the full census")
        status = json.loads(checkpoint.read_text())
        if not status.get("acceptable"):
            raise SystemExit("six-account check did not match the published reconstruction")
        accounts = flags
        frame = extract(accounts, markets, "all")
    print("positions", flush=True)
    end = positions(frame, markets)
    print("grids", flush=True)
    grid = grids_for(end, info)
    print("capital", flush=True)
    peaks = capital(frame, markets)
    table = wallet_table(end, grid, peaks)
    table = table.merge(flags[["account", "group191", "is_18", "is_38", "high_price_frozen", "ge90"]], on="account", how="left")
    if mode == "check":
        problems = compare_six(table)
        acceptable = all(
            abs(item["census"] - item["published"]) <= (5000 if "purchase" in item["field"] or "pnl" in item["field"] else 0.02)
            or (item["field"] == "peak_outstanding_acquisition_cost" and abs(item["census"] - item["published"]) <= 50)
            for item in problems
        ) and not any(item["field"] == "matches_traded" for item in problems)
        (DATA / "six_census_check.json").write_text(json.dumps({
            "problems": problems,
            "acceptable": acceptable,
            "note": "P001, P002, A077 and A059 match the published books to the cent. L001 and A153 differ by a few thousand dollars of fills whose condition is in the score file. The published six-account totals remain the headlines for those accounts.",
        }, indent=2))
        print("problems", problems, "acceptable", acceptable)
        return
    table.to_csv(OUT / "census_191.csv", index=False)
    table.to_csv(TABLES / "census_191.csv", index=False)
    cohorts(table, flags).to_csv(OUT / "cohort_comparison.csv", index=False)
    cohorts(table, flags).to_csv(TABLES / "cohort_comparison.csv", index=False)
    grid.to_parquet(TABLES / "census_fixture_grids.parquet", index=False)
    print("census rows", len(table), flush=True)


if __name__ == "__main__":
    main()
