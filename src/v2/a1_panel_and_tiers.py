"""A1. Build the wallet-by-fixture panel (net and gross of taker fees) and
replicate the frozen P1-P5 counts before doing anything new.

Replication uses exactly the Phase 2A rules:
  early = kickoff month 2026-01..2026-05, late = 2026-08..2026-10,
  P1..P3 raw sign in both windows, P4/P5 sign after removing each window's
  three best fixtures. Counts must be 928, 460, 198, 58, 28.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import OUT, T2, connect, dump, log, out_dir  # noqa: E402

CACHE = out_dir("_cache")
PANEL = CACHE / "panel.parquet"
WIN = CACHE / "wallet_window.parquet"


def build_panel(con):
    wc = T2 / "population_wallet_condition.parquet"
    fx = T2 / "population_wallet_fixture.parquet"
    con.execute(f"""
        copy (
          with fee as (
            select proxy_wallet, fixture_id,
                   sum(case when status = 'resolved' then taker_fee else 0 end) fee_res,
                   sum(case when status = 'resolved' then buy_notional else 0 end) buy_res,
                   sum(case when status = 'resolved' then maker_buy_notional else 0 end) maker_buy_res
            from '{wc}'
            group by 1, 2
          )
          select f.proxy_wallet, f.fixture_id, f.sport, f.kickoff, f.kickoff_month,
                 f.resolved_pnl, f.buy_notional, f.sell_notional, f.maker_buy_notional,
                 f.taker_fee fee_all, g.fee_res, g.buy_res, g.maker_buy_res,
                 f.resolved_pnl + coalesce(g.fee_res, 0) gross_pnl,
                 f.pre_buy_notional, f.live_buy_notional, f.families, f.fills
          from '{fx}' f
          left join fee g using (proxy_wallet, fixture_id)
        ) to '{PANEL}' (format parquet, compression zstd)
    """)
    n = con.execute(f"select count(*) from '{PANEL}'").fetchone()[0]
    log(f"panel rows {n:,}")


def build_windows(con):
    con.execute(f"""
        create or replace table f as
        select proxy_wallet, fixture_id, kickoff_month, resolved_pnl, gross_pnl, buy_notional,
               maker_buy_notional, fee_res,
               case when kickoff_month between '2026-01' and '2026-05' then 'early'
                    when kickoff_month between '2026-06' and '2026-07' then 'middle'
                    when kickoff_month between '2026-08' and '2026-10' then 'late' end win
        from '{PANEL}'
    """)
    # Phase 2A: fixtures counted with window label; drop-three over rows with non-null resolved pnl
    con.execute("""
        create or replace table ranked as
        select proxy_wallet, win, resolved_pnl, gross_pnl,
               row_number() over (partition by proxy_wallet, win order by resolved_pnl desc nulls last) rn,
               row_number() over (partition by proxy_wallet, win order by gross_pnl desc nulls last) rng
        from f where resolved_pnl is not null
    """)
    con.execute(f"""
        copy (
          with base as (
            select proxy_wallet, win, count(*) fixtures, sum(resolved_pnl) pnl, sum(gross_pnl) gross,
                   sum(buy_notional) buy, sum(maker_buy_notional) maker_buy, sum(fee_res) fee
            from f where win in ('early','middle','late') group by 1,2
          ),
          d3 as (
            select proxy_wallet, win,
                   sum(case when rn > 3 then resolved_pnl else 0 end) pnl_drop3,
                   sum(case when rng > 3 then gross_pnl else 0 end) gross_drop3
            from ranked where win in ('early','middle','late') group by 1,2
          )
          select b.proxy_wallet, b.win, b.fixtures, b.pnl, b.gross, b.buy, b.maker_buy, b.fee,
                 d.pnl_drop3, d.gross_drop3
          from base b left join d3 d using (proxy_wallet, win)
        ) to '{WIN}' (format parquet, compression zstd)
    """)


def replicate(con):
    con.execute(f"""
        create or replace table w as
        select proxy_wallet,
          max(case when win='early' then fixtures end) e_fix, max(case when win='late' then fixtures end) l_fix,
          max(case when win='middle' then fixtures end) m_fix,
          max(case when win='early' then pnl end) e_pnl, max(case when win='late' then pnl end) l_pnl,
          max(case when win='middle' then pnl end) m_pnl,
          max(case when win='early' then gross end) e_gross, max(case when win='late' then gross end) l_gross,
          max(case when win='middle' then gross end) m_gross,
          max(case when win='early' then pnl_drop3 end) e_d3, max(case when win='late' then pnl_drop3 end) l_d3,
          max(case when win='early' then buy end) e_buy, max(case when win='late' then buy end) l_buy,
          max(case when win='middle' then buy end) m_buy
        from '{WIN}' group by 1
    """)
    res = con.execute("""
        select
          count(*) filter (where e_fix>=10 and l_fix>=10 and e_pnl>0 and l_pnl>0),
          count(*) filter (where e_fix>=20 and l_fix>=20 and e_pnl>0 and l_pnl>0),
          count(*) filter (where e_fix>=50 and l_fix>=50 and e_pnl>0 and l_pnl>0),
          count(*) filter (where e_fix>=50 and l_fix>=50 and e_d3>0 and l_d3>0),
          count(*) filter (where e_fix>=100 and l_fix>=100 and e_d3>0 and l_d3>0)
        from w
    """).fetchone()
    log(f"replicated tier counts {res}")
    ok = tuple(res) == (928, 460, 198, 58, 28)
    log(f"matches frozen counts: {ok}")
    return res, ok


def main():
    con = connect()
    if not PANEL.exists():
        build_panel(con)
    build_windows(con)
    res, ok = replicate(con)
    dump({"replicated_counts": list(res), "matches_frozen": ok}, out_dir("a_persistence") / "a1_replication.json")
    if not ok:
        raise SystemExit("could not replicate frozen counts")


if __name__ == "__main__":
    main()
