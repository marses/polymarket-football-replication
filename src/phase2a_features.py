"""Phase 2A wallet features from the corrected population tables.

Cohorts use early (Jan–May) and late (Aug–Oct) only. June–July is held out.
World Cup P&L is not a selection input.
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


import duckdb

ROOT = _repo_root()
T = ROOT / "output" / "tables_v2"
OUT = ROOT / "output" / "phase2a"
FILLS = str(ROOT / "data" / "raw" / "population_2026_v2" / "fills" / "*.parquet")
WC = str(ROOT / "data" / "raw" / "wc" / "*.parquet")
SETTLE = str(ROOT / "data" / "raw" / "population_2026" / "settlement.parquet")


def log(msg: str) -> None:
    print(msg, flush=True)


def connect() -> duckdb.DuckDBPyConnection:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "tmp").mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    con.execute("set threads=6")
    con.execute("set memory_limit='18GB'")
    con.execute(f"set temp_directory='{OUT / 'tmp'}'")
    return con


def main() -> None:
    con = connect()
    fx = T / "population_wallet_fixture.parquet"
    sm = T / "population_wallet_summary.parquet"
    wc = T / "population_wallet_condition.parquet"
    tok = T / "population_wallet_token.parquet"
    day = T / "population_wallet_fixture_day.parquet"

    log("windows and cohorts")
    con.execute(f"""
        create table win as
        with f as (
          select proxy_wallet, fixture_id, kickoff_month, resolved_pnl, buy_notional, sport,
            case
              when kickoff_month between '2026-01' and '2026-05' then 'early'
              when kickoff_month between '2026-06' and '2026-07' then 'middle'
              when kickoff_month between '2026-08' and '2026-10' then 'late'
            end win
          from '{fx}'
        ),
        base as (
          select proxy_wallet, win, count(*) fixtures, sum(resolved_pnl) pnl, sum(buy_notional) buy
          from f
          where win in ('early', 'late')
          group by 1, 2
        ),
        ranked as (
          select proxy_wallet, win, resolved_pnl,
            row_number() over (partition by proxy_wallet, win order by resolved_pnl desc nulls last) rn
          from f
          where win in ('early', 'late') and resolved_pnl is not null
        ),
        drop3 as (
          select proxy_wallet, win,
            sum(case when rn > 3 then resolved_pnl else 0 end) pnl_drop3
          from ranked
          group by 1, 2
        )
        select
          b.proxy_wallet,
          max(case when b.win = 'early' then b.fixtures end) early_fixtures,
          max(case when b.win = 'late' then b.fixtures end) late_fixtures,
          max(case when b.win = 'early' then b.pnl end) early_pnl,
          max(case when b.win = 'late' then b.pnl end) late_pnl,
          max(case when b.win = 'early' then b.buy end) early_buy,
          max(case when b.win = 'late' then b.buy end) late_buy,
          max(case when d.win = 'early' then d.pnl_drop3 end) early_drop3,
          max(case when d.win = 'late' then d.pnl_drop3 end) late_drop3
        from base b
        left join drop3 d using (proxy_wallet, win)
        group by 1
    """)
    con.execute(f"""
        create table base as
        select
          s.proxy_wallet,
          w.early_fixtures, w.late_fixtures, w.early_pnl, w.late_pnl,
          w.early_buy, w.late_buy, w.early_drop3, w.late_drop3,
          s.fixtures, s.buy_notional, s.sell_notional, s.pnl, s.pnl_per_buy,
          s.taker_fee, s.maker_buy_notional, s.maker_notional, s.traded_notional,
          s.buy_shares, s.sell_shares, s.conditions, s.active_months, s.active_days,
          s.maker_buy_share, s.maker_trade_share, s.sell_share_of_buys, s.vwap_entry,
          s.families_per_fixture, s.median_fixture_buy, s.p90_fixture_buy, s.max_fixture_buy,
          s.top1_share, s.top3_share, s.top10_share, s.positive_pnl,
          s.fills,
          (s.maker_notional - s.maker_buy_notional) / nullif(s.sell_notional, 0) maker_sell_share,
          s.taker_fee / nullif(s.buy_notional, 0) fee_per_buy
        from '{sm}' s
        left join win w using (proxy_wallet)
    """)
    counts = con.execute("""
        select
          count(*) filter (where early_fixtures >= 10 and late_fixtures >= 10 and early_pnl > 0 and late_pnl > 0),
          count(*) filter (where early_fixtures >= 20 and late_fixtures >= 20 and early_pnl > 0 and late_pnl > 0),
          count(*) filter (where early_fixtures >= 50 and late_fixtures >= 50 and early_pnl > 0 and late_pnl > 0),
          count(*) filter (where early_fixtures >= 50 and late_fixtures >= 50 and early_drop3 > 0 and late_drop3 > 0),
          count(*) filter (where early_fixtures >= 100 and late_fixtures >= 100 and early_drop3 > 0 and late_drop3 > 0)
        from base
    """).fetchone()
    log(f"tier counts {counts}")
    if counts != (928, 460, 198, 58, 28):
        raise SystemExit(f"frozen tier counts changed: {counts}")

    con.execute("""
        create table cohort as
        select proxy_wallet, cohort from (
          select proxy_wallet, 'P1' cohort from base
            where early_fixtures >= 10 and late_fixtures >= 10 and early_pnl > 0 and late_pnl > 0
          union all
          select proxy_wallet, 'P2' from base
            where early_fixtures >= 20 and late_fixtures >= 20 and early_pnl > 0 and late_pnl > 0
          union all
          select proxy_wallet, 'P3' from base
            where early_fixtures >= 50 and late_fixtures >= 50 and early_pnl > 0 and late_pnl > 0
          union all
          select proxy_wallet, 'P4' from base
            where early_fixtures >= 50 and late_fixtures >= 50 and early_drop3 > 0 and late_drop3 > 0
          union all
          select proxy_wallet, 'P5' from base
            where early_fixtures >= 100 and late_fixtures >= 100 and early_drop3 > 0 and late_drop3 > 0
          union all
          select proxy_wallet, 'P4_only' from base
            where early_fixtures >= 50 and late_fixtures >= 50 and early_drop3 > 0 and late_drop3 > 0
              and not (early_fixtures >= 100 and late_fixtures >= 100 and early_drop3 > 0 and late_drop3 > 0)
          union all
          select proxy_wallet, 'reversal_50' from base
            where early_fixtures >= 50 and late_fixtures >= 50 and early_pnl > 0 and late_pnl <= 0
          union all
          select proxy_wallet, 'reversal_100' from base
            where early_fixtures >= 100 and late_fixtures >= 100 and early_pnl > 0 and late_pnl <= 0
          union all
          select proxy_wallet, 'persist_neg_50' from base
            where early_fixtures >= 50 and late_fixtures >= 50 and early_pnl <= 0 and late_pnl <= 0
          union all
          select proxy_wallet, 'persist_neg_100' from base
            where early_fixtures >= 100 and late_fixtures >= 100 and early_pnl <= 0 and late_pnl <= 0
          union all
          select proxy_wallet, 'recover_50' from base
            where early_fixtures >= 50 and late_fixtures >= 50 and early_pnl <= 0 and late_pnl > 0
          union all
          select proxy_wallet, 'recover_100' from base
            where early_fixtures >= 100 and late_fixtures >= 100 and early_pnl <= 0 and late_pnl > 0
          union all
          select proxy_wallet, 'large_maker_1m_50' from base
            where buy_notional >= 1000000 and maker_buy_share >= 0.5
              and early_fixtures >= 50 and late_fixtures >= 50
          union all
          select proxy_wallet, 'large_maker_1m_70' from base
            where buy_notional >= 1000000 and maker_buy_share >= 0.7
              and early_fixtures >= 50 and late_fixtures >= 50
          union all
          select proxy_wallet, 'large_maker_1m_90' from base
            where buy_notional >= 1000000 and maker_buy_share >= 0.9
              and early_fixtures >= 50 and late_fixtures >= 50
          union all
          select proxy_wallet, 'robust_winner_maker' from base
            where buy_notional >= 1000000 and maker_buy_share >= 0.5
              and early_fixtures >= 50 and late_fixtures >= 50
              and early_drop3 > 0 and late_drop3 > 0
          union all
          select proxy_wallet, 'reversing_maker' from base
            where buy_notional >= 1000000 and maker_buy_share >= 0.5
              and early_fixtures >= 50 and late_fixtures >= 50
              and early_pnl > 0 and late_pnl <= 0
          union all
          select proxy_wallet, 'losing_maker' from base
            where buy_notional >= 1000000 and maker_buy_share >= 0.5
              and early_fixtures >= 50 and late_fixtures >= 50
              and early_pnl <= 0 and late_pnl <= 0
          union all
          select proxy_wallet, 'recovering_maker' from base
            where buy_notional >= 1000000 and maker_buy_share >= 0.5
              and early_fixtures >= 50 and late_fixtures >= 50
              and early_pnl <= 0 and late_pnl > 0
          union all
          select proxy_wallet, 'small_robust_p4' from base
            where buy_notional < 25000
              and early_fixtures >= 50 and late_fixtures >= 50
              and early_drop3 > 0 and late_drop3 > 0
          union all
          select proxy_wallet, 'small_robust_p3' from base
            where buy_notional < 25000
              and early_fixtures >= 50 and late_fixtures >= 50
              and early_pnl > 0 and late_pnl > 0
          union all
          select proxy_wallet, 'small_loser_50' from base
            where buy_notional < 25000
              and early_fixtures >= 50 and late_fixtures >= 50
              and (early_pnl <= 0 or late_pnl <= 0)
              and not (early_pnl > 0 and late_pnl > 0)
        )
    """)
    con.execute(f"""
        copy (select * from cohort order by cohort, proxy_wallet)
        to '{OUT / 'phase2a_cohort_membership.parquet'}' (format parquet, compression zstd)
    """)
    log(con.execute("select cohort, count(*) from cohort group by 1 order by 1").fetchall())

    con.execute("""
        create table universe as
        select distinct proxy_wallet from base
        where (early_fixtures >= 10 and late_fixtures >= 10)
           or buy_notional >= 100000
           or proxy_wallet in (select proxy_wallet from cohort)
    """)
    log(f"universe {con.execute('select count(*) from universe').fetchone()[0]}")

    log("family and competition mix")
    con.execute(f"""
        create table fixfam as
        select proxy_wallet, fixture_id,
          count(distinct condition_id) conditions,
          count(distinct family) n_families,
          bit_or(case family
            when 'moneyline' then 1
            when 'totals' then 2
            when 'both_teams_to_score' then 4
            when 'spreads' then 8
            else 16 end) mask,
          sum(buy_notional) buy,
          sum(sell_notional) sell,
          sum(buy_shares) buy_shares,
          sum(sell_shares) sell_shares,
          sum(case when status = 'resolved' then pnl end) pnl
        from '{wc}'
        where proxy_wallet in (select proxy_wallet from universe)
        group by 1, 2
    """)
    con.execute(f"""
        create table fam_wallet as
        select proxy_wallet,
          avg(n_families) mean_families,
          median(n_families) median_families,
          avg((n_families = 1)::int) frac_fixtures_1_family,
          avg((n_families = 2)::int) frac_fixtures_2_family,
          avg((n_families = 3)::int) frac_fixtures_3_family,
          avg((n_families >= 4)::int) frac_fixtures_4_family,
          avg((mask = 1)::int) frac_moneyline_only,
          avg((mask = 2)::int) frac_total_only,
          avg((mask = 3)::int) frac_moneyline_total,
          avg((mask = 9)::int) frac_moneyline_spread,
          avg((mask = 6)::int) frac_total_btts,
          avg((n_families >= 3)::int) frac_3plus_families,
          avg((mask = 15)::int) frac_all_4,
          median(conditions) median_conditions_per_fixture,
          quantile_cont(conditions, 0.75) p75_conditions_per_fixture,
          quantile_cont(conditions, 0.90) p90_conditions_per_fixture,
          avg((buy_shares > 0 and sell_shares <= 0.05 * buy_shares)::int) frac_fixtures_held,
          count(*) n_fixtures_seen
        from fixfam
        group by 1
    """)
    con.execute(f"""
        create table sport_wallet as
        select proxy_wallet,
          sum(case when sport = 'epl' then buy_notional else 0 end) / nullif(sum(buy_notional), 0) buy_share_epl,
          sum(case when sport = 'lal' then buy_notional else 0 end) / nullif(sum(buy_notional), 0) buy_share_lal,
          sum(case when sport = 'sea' then buy_notional else 0 end) / nullif(sum(buy_notional), 0) buy_share_sea,
          sum(case when sport = 'bun' then buy_notional else 0 end) / nullif(sum(buy_notional), 0) buy_share_bun,
          sum(case when sport = 'fl1' then buy_notional else 0 end) / nullif(sum(buy_notional), 0) buy_share_fl1,
          sum(case when sport = 'ucl' then buy_notional else 0 end) / nullif(sum(buy_notional), 0) buy_share_ucl,
          sum(case when sport = 'uel' then buy_notional else 0 end) / nullif(sum(buy_notional), 0) buy_share_uel,
          sum(case when sport = 'fifwc' then buy_notional else 0 end) / nullif(sum(buy_notional), 0) buy_share_fifwc,
          sum(case when sport = 'epl' then resolved_pnl end) pnl_epl,
          sum(case when sport = 'lal' then resolved_pnl end) pnl_lal,
          sum(case when sport = 'sea' then resolved_pnl end) pnl_sea,
          sum(case when sport = 'bun' then resolved_pnl end) pnl_bun,
          sum(case when sport = 'fl1' then resolved_pnl end) pnl_fl1,
          sum(case when sport = 'ucl' then resolved_pnl end) pnl_ucl,
          sum(case when sport = 'uel' then resolved_pnl end) pnl_uel,
          sum(case when sport = 'fifwc' then resolved_pnl end) pnl_fifwc,
          sum(case when sport = 'epl' then buy_notional else 0 end) buy_epl,
          sum(case when sport = 'lal' then buy_notional else 0 end) buy_lal,
          sum(case when sport = 'sea' then buy_notional else 0 end) buy_sea,
          sum(case when sport = 'bun' then buy_notional else 0 end) buy_bun,
          sum(case when sport = 'fl1' then buy_notional else 0 end) buy_fl1,
          sum(case when sport = 'ucl' then buy_notional else 0 end) buy_ucl,
          sum(case when sport = 'uel' then buy_notional else 0 end) buy_uel,
          sum(case when sport = 'fifwc' then buy_notional else 0 end) buy_fifwc,
          count(distinct case when sport = 'fifwc' then fixture_id end) fifwc_fixtures
        from '{fx}'
        where proxy_wallet in (select proxy_wallet from universe)
        group by 1
    """)
    con.execute(f"""
        create table family_buy as
        select proxy_wallet,
          sum(case when family = 'moneyline' then buy_notional else 0 end) / nullif(sum(buy_notional), 0) buy_share_moneyline,
          sum(case when family = 'totals' then buy_notional else 0 end) / nullif(sum(buy_notional), 0) buy_share_totals,
          sum(case when family = 'both_teams_to_score' then buy_notional else 0 end) / nullif(sum(buy_notional), 0) buy_share_btts,
          sum(case when family = 'spreads' then buy_notional else 0 end) / nullif(sum(buy_notional), 0) buy_share_spreads
        from '{wc}'
        where proxy_wallet in (select proxy_wallet from universe)
        group by 1
    """)

    log("token breadth, both sides, average-cost split")
    con.execute(f"""
        create table tok as
        select
          t.proxy_wallet, t.condition_id, t.token_id, t.outcome_index,
          t.buy_shares, t.sell_shares, t.buy_notional, t.sell_notional, t.taker_fee,
          c.fixture_id, c.family, c.kickoff, c.source,
          s.payout_0, s.payout_1, s.status
        from '{tok}' t
        join '{T / 'population_conditions.parquet'}' c using (condition_id)
        left join '{SETTLE}' s using (condition_id)
        where t.proxy_wallet in (select proxy_wallet from universe)
          and t.outcome_index in (0, 1)
    """)
    con.execute("""
        create table cond_pair as
        select
          proxy_wallet, condition_id,
          any_value(fixture_id) fixture_id,
          any_value(status) status,
          any_value(source) source,
          any_value(payout_0) payout_0,
          any_value(payout_1) payout_1,
          sum(case when outcome_index = 0 then buy_shares else 0 end) buy0,
          sum(case when outcome_index = 1 then buy_shares else 0 end) buy1,
          sum(case when outcome_index = 0 then sell_shares else 0 end) sell0,
          sum(case when outcome_index = 1 then sell_shares else 0 end) sell1,
          sum(case when outcome_index = 0 then buy_notional else 0 end) bn0,
          sum(case when outcome_index = 1 then buy_notional else 0 end) bn1,
          sum(case when outcome_index = 0 then sell_notional else 0 end) sn0,
          sum(case when outcome_index = 1 then sell_notional else 0 end) sn1,
          sum(buy_shares) buy_shares,
          sum(sell_shares) sell_shares,
          sum(buy_notional) buy_notional,
          sum(sell_notional) sell_notional,
          sum(taker_fee) taker_fee,
          count(*) tokens,
          sum((buy_shares > 0)::int) outcomes_bought
        from tok
        group by 1, 2
    """)
    con.execute("""
        create table cond_econ as
        select *,
          least(buy0, buy1) paired_qty,
          abs(buy0 - buy1) unpaired_qty,
          case when buy0 > 0 then bn0 / buy0 end vwap0,
          case when buy1 > 0 then bn1 / buy1 end vwap1,
          (buy0 > 0 and buy1 > 0) both_sides,
          (buy0 > 0 and buy1 = 0) only0,
          (buy1 > 0 and buy0 = 0) only1,
          (sell_shares > 0) any_sale
        from cond_pair
    """)
    con.execute("""
        create table cond_cost as
        select *,
          case when both_sides then paired_qty * (vwap0 + vwap1) end paired_cash,
          case
            when buy0 > buy1 and buy0 > 0 then (buy0 - buy1) * vwap0
            when buy1 > buy0 and buy1 > 0 then (buy1 - buy0) * vwap1
            else 0 end unpaired_cash,
          case when both_sides and status = 'resolved' and payout_0 is not null
            then paired_qty * (payout_0 + payout_1) - paired_qty * (vwap0 + vwap1) end paired_hold_pnl
        from cond_econ
    """)
    # Average-cost realised versus settlement, per token, then summed.
    con.execute("""
        create table token_split as
        with x as (
          select
            proxy_wallet, condition_id, outcome_index, status,
            buy_shares, sell_shares, buy_notional, sell_notional, taker_fee,
            case outcome_index when 0 then payout_0 when 1 then payout_1 end payout,
            least(sell_shares, buy_shares) sold_shares
          from tok
        ),
        y as (
          select *,
            case when buy_shares > 0 then buy_notional / buy_shares end vwap,
            case when sell_shares > 0 then sell_notional * sold_shares / sell_shares else 0 end sold_proceeds,
            case when sell_shares > sold_shares then sell_notional - sell_notional * sold_shares / sell_shares else 0 end extra_proceeds,
            buy_shares - sell_shares end_shares
          from x
        )
        select
          proxy_wallet,
          sum(case when buy_shares > 0 then sold_proceeds - sold_shares * vwap else 0 end) realized_trading,
          sum(case
                when status = 'resolved' and end_shares >= 0 and buy_shares > 0
                  then end_shares * payout - (buy_shares - sold_shares) * vwap
                when status = 'resolved' and end_shares < 0
                  then end_shares * payout + extra_proceeds
                else 0 end) settlement_component,
          sum(case when sell_shares > buy_shares then (sell_shares - buy_shares) * (sell_notional / nullif(sell_shares, 0)) else 0 end) short_sell_notional
        from y
        group by 1
    """)
    con.execute("""
        create table pair_wallet as
        select
          proxy_wallet,
          avg(both_sides::int) frac_conditions_both_sides,
          avg(only0::int) frac_conditions_only_outcome0,
          avg(only1::int) frac_conditions_only_outcome1,
          avg(any_sale::int) frac_conditions_with_sale,
          sum(case when both_sides then buy_notional else 0 end) / nullif(sum(buy_notional), 0) frac_buy_both_sides,
          sum(2 * paired_qty) / nullif(sum(buy_shares), 0) paired_share_of_shares,
          sum(paired_cash) paired_cash,
          sum(unpaired_cash) unpaired_cash,
          sum(unpaired_cash) / nullif(sum(buy_notional), 0) unpaired_cost_ratio,
          sum(unpaired_qty) / nullif(sum(buy_shares), 0) unpaired_share_ratio,
          sum(paired_qty * (vwap0 + vwap1)) / nullif(sum(paired_qty), 0) wmean_combined_price,
          median(case when both_sides then vwap0 + vwap1 end) median_combined_price,
          sum(case when status = 'resolved' then paired_hold_pnl end) paired_hold_pnl,
          count(*) filter (where both_sides) n_both_conditions
        from cond_cost
        group by 1
    """)
    con.execute("""
        create table fix_tok as
        select proxy_wallet, fixture_id,
          count(distinct condition_id) conditions,
          count(distinct token_id) tokens,
          sum((buy_shares > 0)::int) outcomes_bought,
          sum(buy_notional) buy,
          sum(case when outcome_index = 0 then buy_shares else 0 end) buy0,
          sum(case when outcome_index = 1 then buy_shares else 0 end) buy1,
          sum(case when outcome_index = 0 then buy_notional else 0 end) bn0,
          sum(case when outcome_index = 1 then buy_notional else 0 end) bn1
        from tok
        group by 1, 2
    """)
    con.execute("""
        create table fix_breadth as
        with x as (
          select *,
            least(buy0, buy1) paired_qty,
            case when buy0 > buy1 and buy0 > 0 then (buy0 - buy1) * (bn0 / buy0)
                 when buy1 > buy0 and buy1 > 0 then (buy1 - buy0) * (bn1 / buy1)
                 else 0 end unpaired_cash
          from fix_tok
        )
        select proxy_wallet,
          median(tokens) median_tokens_per_fixture,
          quantile_cont(tokens, 0.75) p75_tokens_per_fixture,
          quantile_cont(tokens, 0.90) p90_tokens_per_fixture,
          median(outcomes_bought) median_outcomes_per_fixture,
          quantile_cont(outcomes_bought, 0.75) p75_outcomes_per_fixture,
          quantile_cont(outcomes_bought, 0.90) p90_outcomes_per_fixture,
          avg((buy > 0 and unpaired_cash / buy > 0.25)::int) frac_fixtures_unpaired_gt_25
        from x
        group by 1
    """)
    con.execute(f"""
        create table conc as
        with r as (
          select proxy_wallet, buy_notional,
            row_number() over (partition by proxy_wallet order by buy_notional desc) rn,
            sum(buy_notional) over (partition by proxy_wallet) tot
          from '{fx}'
          where proxy_wallet in (select proxy_wallet from universe)
        )
        select proxy_wallet,
          sum(case when rn = 1 then buy_notional end) / nullif(max(tot), 0) top1_buy_share,
          sum(case when rn <= 3 then buy_notional end) / nullif(max(tot), 0) top3_buy_share,
          sum(case when rn <= 10 then buy_notional end) / nullif(max(tot), 0) top10_buy_share
        from r
        group by 1
    """)
    con.execute(f"""
        create table dayload as
        with d as (
          select proxy_wallet, trade_day, count(distinct fixture_id) n_fix
          from '{day}'
          where proxy_wallet in (select proxy_wallet from universe)
          group by 1, 2
        )
        select proxy_wallet,
          sum(n_fix) * 1.0 / count(*) fixtures_per_active_day,
          max(n_fix) max_fixtures_same_day,
          count(*) active_trade_days
        from d
        group by 1
    """)

    log("fill scan: price, maker fills, round trips, pair timing")
    con.execute(f"""
        create table price as
        with fills as (
          select proxy_wallet, side, price, size, is_taker
          from read_parquet('{FILLS}', union_by_name=true)
          where proxy_wallet in (select proxy_wallet from universe)
          union all
          select proxy_wallet, side, price, size, is_taker
          from read_parquet('{WC}', union_by_name=true)
          where proxy_wallet in (select proxy_wallet from universe)
        )
        select proxy_wallet,
          count(*) fills_scanned,
          sum((not is_taker)::int) * 1.0 / count(*) maker_fill_share,
          sum(case when side = 'BUY' then price * size else 0 end) buy_notional_fills,
          sum(case when side = 'BUY' then price * price * size else 0 end)
            / nullif(sum(case when side = 'BUY' then price * size else 0 end), 0) notional_weighted_mean_price,
          median(case when side = 'BUY' then price end) median_fill_price_unweighted,
          sum(case when side = 'BUY' and price < 0.01 then price * size else 0 end) buy_lt_01,
          sum(case when side = 'BUY' and price >= 0.01 and price < 0.05 then price * size else 0 end) buy_01_05,
          sum(case when side = 'BUY' and price >= 0.05 and price < 0.10 then price * size else 0 end) buy_05_10,
          sum(case when side = 'BUY' and price >= 0.10 and price < 0.25 then price * size else 0 end) buy_10_25,
          sum(case when side = 'BUY' and price >= 0.25 and price < 0.50 then price * size else 0 end) buy_25_50,
          sum(case when side = 'BUY' and price >= 0.50 and price < 0.75 then price * size else 0 end) buy_50_75,
          sum(case when side = 'BUY' and price >= 0.75 and price < 0.90 then price * size else 0 end) buy_75_90,
          sum(case when side = 'BUY' and price >= 0.90 and price < 0.95 then price * size else 0 end) buy_90_95,
          sum(case when side = 'BUY' and price >= 0.95 and price <= 0.99 then price * size else 0 end) buy_95_99,
          sum(case when side = 'BUY' and price > 0.99 then price * size else 0 end) buy_gt_99
        from fills
        group by 1
    """)
    log(f"price wallets {con.execute('select count(*) from price').fetchone()[0]}")
    con.execute(f"""
        create table roundtrip as
        with fills as (
          select proxy_wallet, token_id, timestamp, side, price * size notional,
            case when side = 'BUY' then 0 else 1 end side_ord
          from read_parquet('{FILLS}', union_by_name=true)
          where proxy_wallet in (select proxy_wallet from universe)
          union all
          select proxy_wallet, token_id, timestamp, side, price * size notional,
            case when side = 'BUY' then 0 else 1 end side_ord
          from read_parquet('{WC}', union_by_name=true)
          where proxy_wallet in (select proxy_wallet from universe)
        ),
        marked as (
          select *,
            max(case when side = 'BUY' then timestamp end) over (
              partition by proxy_wallet, token_id
              order by timestamp, side_ord
              rows between unbounded preceding and current row
            ) last_buy_ts
          from fills
        )
        select proxy_wallet,
          sum(case when side = 'SELL' and last_buy_ts is not null then notional else 0 end) sell_after_buy,
          median(case when side = 'SELL' and last_buy_ts is not null then timestamp - last_buy_ts end) median_secs_since_last_buy,
          sum(case when side = 'SELL' and last_buy_ts is not null and timestamp - last_buy_ts < 10 then notional else 0 end) sell_lt_10s,
          sum(case when side = 'SELL' and last_buy_ts is not null and timestamp - last_buy_ts >= 10 and timestamp - last_buy_ts < 60 then notional else 0 end) sell_10_60s,
          sum(case when side = 'SELL' and last_buy_ts is not null and timestamp - last_buy_ts >= 60 and timestamp - last_buy_ts < 300 then notional else 0 end) sell_1_5m,
          sum(case when side = 'SELL' and last_buy_ts is not null and timestamp - last_buy_ts >= 300 and timestamp - last_buy_ts < 900 then notional else 0 end) sell_5_15m,
          sum(case when side = 'SELL' and last_buy_ts is not null and timestamp - last_buy_ts >= 900 and timestamp - last_buy_ts < 3600 then notional else 0 end) sell_15_60m,
          sum(case when side = 'SELL' and last_buy_ts is not null and timestamp - last_buy_ts >= 3600 and timestamp - last_buy_ts < 21600 then notional else 0 end) sell_1_6h,
          sum(case when side = 'SELL' and last_buy_ts is not null and timestamp - last_buy_ts >= 21600 then notional else 0 end) sell_gt_6h
        from marked
        group by 1
    """)
    log("round trips done")
    con.execute(f"""
        create table pair_gap as
        with buys as (
          select proxy_wallet, condition_id, outcome_index, timestamp, size
          from read_parquet('{FILLS}', union_by_name=true)
          where side = 'BUY' and proxy_wallet in (select proxy_wallet from universe)
          union all
          select proxy_wallet, condition_id, outcome_index, timestamp, size
          from read_parquet('{WC}', union_by_name=true)
          where side = 'BUY' and proxy_wallet in (select proxy_wallet from universe)
        ),
        cum as (
          select *,
            sum(size) over (
              partition by proxy_wallet, condition_id, outcome_index
              order by timestamp
              rows between unbounded preceding and current row
            ) cum
          from buys
        ),
        tgt as (
          select proxy_wallet, condition_id,
            least(
              sum(case when outcome_index = 0 then size else 0 end),
              sum(case when outcome_index = 1 then size else 0 end)
            ) paired
          from buys
          group by 1, 2
          having sum(case when outcome_index = 0 then size else 0 end) > 0
             and sum(case when outcome_index = 1 then size else 0 end) > 0
        ),
        hit as (
          select c.proxy_wallet, c.condition_id, c.outcome_index, min(c.timestamp) t_hit
          from cum c
          join tgt t using (proxy_wallet, condition_id)
          where c.cum + 1e-9 >= t.paired
          group by 1, 2, 3
        ),
        gap as (
          select proxy_wallet, condition_id, max(t_hit) - min(t_hit) secs
          from hit
          group by 1, 2
          having count(*) = 2
        )
        select proxy_wallet,
          count(*) paired_conditions_timed,
          median(secs) median_pair_completion_secs,
          avg((secs < 10)::int) pair_frac_lt_10s,
          avg((secs >= 10 and secs < 60)::int) pair_frac_10_60s,
          avg((secs >= 60 and secs < 300)::int) pair_frac_1_5m,
          avg((secs >= 300 and secs < 900)::int) pair_frac_5_15m,
          avg((secs >= 900 and secs < 3600)::int) pair_frac_15_60m,
          avg((secs >= 3600 and secs < 21600)::int) pair_frac_1_6h,
          avg((secs >= 21600)::int) pair_frac_gt_6h
        from gap
        group by 1
    """)
    log("pair gaps done")

    log("monthly mechanism")
    con.execute(f"""
        create table month_feat as
        with cond as (
          select proxy_wallet, condition_id, fixture_id, family,
            strftime(to_timestamp(kickoff), '%Y-%m') kick_month,
            buy_notional, sell_shares, buy_shares, pnl, status,
            buy_lt_05 + buy_05_10 as buy_lt_10
          from '{wc}'
          where proxy_wallet in (select proxy_wallet from universe)
        ),
        sided as (
          select proxy_wallet, condition_id,
            (sum((buy_shares > 0)::int) >= 2) both_sides,
            least(
              sum(case when outcome_index = 0 then buy_shares else 0 end),
              sum(case when outcome_index = 1 then buy_shares else 0 end)
            ) paired_qty,
            sum(buy_shares) buy_shares,
            sum(buy_notional) buy_notional,
            abs(
              sum(case when outcome_index = 0 then buy_shares else 0 end)
              - sum(case when outcome_index = 1 then buy_shares else 0 end)
            ) unpaired_qty
          from tok
          group by 1, 2
        ),
        joined as (
          select c.*, b.both_sides, b.paired_qty, b.unpaired_qty, b.buy_shares tok_buy_shares
          from cond c
          left join sided b using (proxy_wallet, condition_id)
        ),
        fam as (
          select proxy_wallet, kick_month, fixture_id, count(distinct family) n_families
          from joined
          group by 1, 2, 3
        ),
        fam_m as (
          select proxy_wallet, kick_month, avg(n_families) families_per_fixture
          from fam
          group by 1, 2
        )
        select
          j.proxy_wallet,
          j.kick_month,
          count(distinct j.fixture_id) fixtures,
          sum(j.buy_notional) buy_notional,
          sum(j.pnl) pnl,
          sum(j.sell_shares) / nullif(sum(j.buy_shares), 0) sell_share,
          sum(j.buy_lt_10) / nullif(sum(j.buy_notional), 0) buy_share_lt_10,
          avg(coalesce(j.both_sides, false)::int) both_sides_frac,
          sum(j.unpaired_qty) / nullif(sum(j.tok_buy_shares), 0) unpaired_share,
          any_value(fm.families_per_fixture) families_per_fixture
        from joined j
        left join fam_m fm using (proxy_wallet, kick_month)
        group by 1, 2
    """)
    # maker share by month already exists; attach it
    con.execute(f"""
        copy (
          select m.*, w.maker_buy_share
          from month_feat m
          left join '{T / 'population_wallet_month.parquet'}' w
            on m.proxy_wallet = w.proxy_wallet and m.kick_month = w.kick_month
        ) to '{OUT / 'phase2a_wallet_month.parquet'}' (format parquet, compression zstd)
    """)
    log("month table written")

    log("assemble wallet features")
    con.execute(f"""
        copy (
          select
            b.*,
            f.mean_families, f.median_families,
            f.frac_fixtures_1_family, f.frac_fixtures_2_family, f.frac_fixtures_3_family, f.frac_fixtures_4_family,
            f.frac_moneyline_only, f.frac_total_only, f.frac_moneyline_total, f.frac_moneyline_spread,
            f.frac_total_btts, f.frac_3plus_families, f.frac_all_4,
            f.median_conditions_per_fixture, f.p75_conditions_per_fixture, f.p90_conditions_per_fixture,
            f.frac_fixtures_held,
            sp.* exclude (proxy_wallet),
            fb.* exclude (proxy_wallet),
            p.frac_conditions_both_sides, p.frac_conditions_only_outcome0, p.frac_conditions_only_outcome1,
            p.frac_conditions_with_sale, p.frac_buy_both_sides, p.paired_share_of_shares,
            p.paired_cash, p.unpaired_cash, p.unpaired_cost_ratio, p.unpaired_share_ratio,
            p.wmean_combined_price, p.median_combined_price, p.paired_hold_pnl, p.n_both_conditions,
            br.* exclude (proxy_wallet),
            c.top1_buy_share, c.top3_buy_share, c.top10_buy_share,
            d.fixtures_per_active_day, d.max_fixtures_same_day,
            ts.realized_trading, ts.settlement_component, ts.short_sell_notional,
            ts.short_sell_notional / nullif(b.sell_notional, 0) short_sell_fraction,
            pr.maker_fill_share, pr.notional_weighted_mean_price, pr.median_fill_price_unweighted,
            pr.buy_lt_01, pr.buy_01_05, pr.buy_05_10, pr.buy_10_25, pr.buy_25_50,
            pr.buy_50_75, pr.buy_75_90, pr.buy_90_95, pr.buy_95_99, pr.buy_gt_99,
            pr.buy_notional_fills,
            (pr.buy_lt_01 + pr.buy_01_05 + pr.buy_05_10) / nullif(pr.buy_notional_fills, 0) buy_share_lt_10,
            (pr.buy_lt_01 + pr.buy_01_05) / nullif(pr.buy_notional_fills, 0) buy_share_lt_05,
            (pr.buy_90_95 + pr.buy_95_99 + pr.buy_gt_99) / nullif(pr.buy_notional_fills, 0) buy_share_ge_90,
            rt.median_secs_since_last_buy,
            rt.sell_lt_10s / nullif(rt.sell_after_buy, 0) sell_frac_lt_10s,
            rt.sell_10_60s / nullif(rt.sell_after_buy, 0) sell_frac_10_60s,
            rt.sell_1_5m / nullif(rt.sell_after_buy, 0) sell_frac_1_5m,
            rt.sell_5_15m / nullif(rt.sell_after_buy, 0) sell_frac_5_15m,
            rt.sell_15_60m / nullif(rt.sell_after_buy, 0) sell_frac_15_60m,
            rt.sell_1_6h / nullif(rt.sell_after_buy, 0) sell_frac_1_6h,
            rt.sell_gt_6h / nullif(rt.sell_after_buy, 0) sell_frac_gt_6h,
            g.paired_conditions_timed, g.median_pair_completion_secs,
            g.pair_frac_lt_10s, g.pair_frac_10_60s, g.pair_frac_1_5m, g.pair_frac_5_15m,
            g.pair_frac_15_60m, g.pair_frac_1_6h, g.pair_frac_gt_6h,
            b.conditions * 1.0 / nullif(b.active_days, 0) conditions_per_active_day
          from base b
          join universe u using (proxy_wallet)
          left join fam_wallet f using (proxy_wallet)
          left join sport_wallet sp using (proxy_wallet)
          left join family_buy fb using (proxy_wallet)
          left join pair_wallet p using (proxy_wallet)
          left join fix_breadth br using (proxy_wallet)
          left join conc c using (proxy_wallet)
          left join dayload d using (proxy_wallet)
          left join token_split ts using (proxy_wallet)
          left join price pr using (proxy_wallet)
          left join roundtrip rt using (proxy_wallet)
          left join pair_gap g using (proxy_wallet)
        ) to '{OUT / 'phase2a_wallet_features.parquet'}' (format parquet, compression zstd)
    """)
    n = con.execute(f"select count(*) from '{OUT / 'phase2a_wallet_features.parquet'}'").fetchone()[0]
    log(f"features {n}")
    wc_overlap = con.execute(f"""
        select count(*) filter (where fifwc_fixtures > 0),
               count(*) filter (where fifwc_fixtures >= 10),
               median(fifwc_fixtures)
        from '{OUT / 'phase2a_wallet_features.parquet'}'
    """).fetchone()
    log(f"fifwc overlap in feature table {wc_overlap}")
    (OUT / "feature_build_done").write_text("ok\n")
    log("feature build done")


if __name__ == "__main__":
    main()
