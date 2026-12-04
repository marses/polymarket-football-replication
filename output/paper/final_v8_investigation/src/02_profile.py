"""Prices, timing, families and cheap contracts for the accounts already defined.

Fine price bands and minute-of-match timing come from the corrected fills.
Club markets have no platform-finish timestamp. A finish bucket is reported
only for World Cup moneylines that have a closed_time. Kickoff plus 90 minutes
is not treated as the final whistle.
"""
from __future__ import annotations

import sys
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import BROAD, COND, DATA, FLAGS, SETTLE, TABLES, WC, WCND, WTOK  # noqa: E402


def log(msg: str) -> None:
    print(msg, flush=True)


def main() -> None:
    DATA.mkdir(parents=True, exist_ok=True)
    TABLES.mkdir(parents=True, exist_ok=True)
    flags = pd.read_parquet(FLAGS)
    con = duckdb.connect()
    con.execute("set memory_limit='5GB'")
    con.execute("set threads=4")
    con.register("flags", flags[["proxy_wallet", "group191", "is_p001", "is_l001", "is_p002", "is_p5", "is_18", "is_31", "is_38", "is_29", "is_91", "is_191"]])

    log("families")
    fam = con.execute(f"""
        select f.group191, c.family,
               sum(c.buy_notional) buy, sum(c.pnl) pnl, sum(c.taker_fee) fee,
               count(*) conditions
        from '{WCND}' c
        join flags f on f.proxy_wallet = c.proxy_wallet
        where c.status = 'resolved' and f.is_191
        group by 1, 2
    """).fetchdf()
    fam.to_csv(TABLES / "table_family_by_191_group.csv", index=False)

    log("cheap contracts and the other outcome")
    cheap = con.execute(f"""
        with n_out as (
            select proxy_wallet, condition_id,
                   count(*) n_tokens,
                   sum(buy_notional) buy,
                   sum(buy_lt_05 + buy_05_10) cheap
            from '{WTOK}'
            where buy_notional > 0
            group by 1, 2
        )
        select f.group191,
               sum(n.cheap) cheap_buy,
               sum(case when n.n_tokens >= 2 then n.cheap else 0 end) cheap_where_other_outcome_also_bought,
               sum(case when n.n_tokens = 1 then n.cheap else 0 end) cheap_with_no_other_outcome,
               sum(n.buy) buy
        from n_out n
        join flags f on f.proxy_wallet = n.proxy_wallet
        where f.is_191 or f.is_p5 or f.is_91
        group by 1
    """).fetchdf()
    cheap.to_csv(TABLES / "table_cheap_contracts.csv", index=False)
    log(cheap.to_string(index=False))

    gap = con.execute(f"""
        select w.proxy_wallet,
               sum(w.sell_shares - w.buy_shares) shares,
               sum(w.sell_notional * (w.sell_shares - w.buy_shares) / nullif(w.sell_shares, 0)) proceeds,
               sum((w.sell_shares - w.buy_shares) *
                   case when w.token_id = s.token_0 then s.payout_0
                        when w.token_id = s.token_1 then s.payout_1 else 0 end) payout_on_excess
        from '{WTOK}' w
        left join '{SETTLE}' s on s.condition_id = w.condition_id
        where w.sell_shares > w.buy_shares + 1
        group by 1
    """).fetchdf()
    gap = gap.merge(flags[["proxy_wallet", "is_p5", "is_p001", "is_p002", "is_191"]], on="proxy_wallet", how="left")
    sub = gap[gap.is_p5.fillna(False) & ~gap.is_p001.fillna(False) & ~gap.is_p002.fillna(False)]
    shares = float(sub.shares.sum())
    proceeds = float(sub.proceeds.sum())
    payout = float(sub.payout_on_excess.sum())
    sale_px = proceeds / shares if shares else None
    range_doc = {
        "wallets": int(sub.proxy_wallet.nunique()),
        "shares": shares,
        "sale_proceeds": proceeds,
        "payout_component_already_in_pnl": payout,
        "net_already_in_pnl": proceeds - payout,
        "sale_price": sale_px,
        "cost_if_acquired_at_sale_price": proceeds,
        "cost_if_acquired_at_five_times_sale_price": proceeds * 5,
        "cost_if_acquired_at_one_dollar": shares,
        "note": "Reported profit includes the proceeds and subtracts payout times the excess shares. It does not subtract an acquisition cost. The three cost rows are assumptions, not estimates.",
    }
    pd.Series(range_doc).to_json(DATA / "excess_cost_range_26.json")
    log(range_doc)

    log("fill scan")
    prof = con.execute(f"""
        with raw as (
            select timestamp, proxy_wallet, condition_id, side, price, size, is_taker
            from read_parquet('{BROAD}', union_by_name=true)
            union all
            select timestamp, proxy_wallet, condition_id, side, price, size, is_taker
            from read_parquet('{WC}', union_by_name=true)
        ),
        j as (
            select f.proxy_wallet, f.side, f.price, f.size, f.is_taker, f.timestamp, c.kickoff
            from raw f
            join flags g on g.proxy_wallet = f.proxy_wallet
            join '{COND}' c on c.condition_id = f.condition_id
            where g.is_191 or g.is_p5 or g.is_91
        )
        select proxy_wallet,
               case
                 when timestamp < kickoff then 'pre'
                 when timestamp < kickoff + 15*60 then 'm00_15'
                 when timestamp < kickoff + 30*60 then 'm15_30'
                 when timestamp < kickoff + 45*60 then 'm30_45'
                 when timestamp < kickoff + 60*60 then 'm45_60'
                 when timestamp < kickoff + 75*60 then 'm60_75'
                 when timestamp < kickoff + 90*60 then 'm75_90'
                 when timestamp < kickoff + 105*60 then 'm90_105'
                 when timestamp < kickoff + 120*60 then 'm105_120'
                 else 'after_120' end bucket,
               case
                 when price < 0.05 then 'lt_05'
                 when price < 0.10 then '05_10'
                 when price < 0.20 then '10_20'
                 when price < 0.40 then '20_40'
                 when price < 0.60 then '40_60'
                 when price < 0.80 then '60_80'
                 when price < 0.90 then '80_90'
                 when price < 0.95 then '90_95'
                 when price < 0.98 then '95_98'
                 when price < 0.99 then '98_99'
                 when price < 0.995 then '99_995'
                 else 'ge_995' end band,
               sum(case when side = 'BUY' then price * size else 0 end) buy,
               sum(case when side = 'BUY' and not is_taker then price * size else 0 end) maker_buy,
               sum(case when side = 'SELL' then price * size else 0 end) sell,
               count(*) fills
        from j
        group by 1, 2, 3
    """).fetchdf()
    prof.to_parquet(DATA / "wallet_timing_price.parquet", index=False)
    log(f"profile rows {len(prof):,} buy {prof.buy.sum():,.0f}")
    log("profile done")


if __name__ == "__main__":
    main()
