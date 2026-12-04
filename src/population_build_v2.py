"""Wallet-token tables from the corrected non-World Cup tape plus the original World Cup tape.

Does not deduplicate either tape. Writes output/tables_v2 and does not touch output/tables.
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
FROZEN_META = ROOT / "data" / "raw" / "population_2026"
V2 = ROOT / "data" / "raw" / "population_2026_v2"
TABLES = ROOT / "output" / "tables_v2"
BROAD = str(V2 / "fills" / "*.parquet")
WC = str(ROOT / "data" / "raw" / "wc" / "*.parquet")
MANIFEST = str(FROZEN_META / "stage_a_manifest.parquet")
WC_MARKETS = str(ROOT / "data" / "processed" / "wc_markets.parquet")


def log(msg: str) -> None:
    print(msg, flush=True)


def main() -> None:
    TABLES.mkdir(parents=True, exist_ok=True)
    markers = list((V2 / "fills").glob("*.done.json"))
    if len(markers) != 9817:
        raise SystemExit(f"corrected tape incomplete: {len(markers)} conditions")
    con = duckdb.connect()
    con.execute("set threads=6")
    con.execute("set memory_limit='18GB'")
    con.execute(f"set temp_directory='{TABLES / 'tmp'}'")
    (TABLES / "tmp").mkdir(parents=True, exist_ok=True)
    fees = []
    missing_fee = 0
    for path in markers:
        meta = json.loads(path.read_text())
        fee = meta.get("fee") or {}
        if not fee:
            missing_fee += 1
        fees.append({
            "condition_id": meta["condition_id"],
            "fee_rate": float(fee.get("fee_rate") or 0),
            "fee_exponent": int(fee.get("fee_exponent") or 1),
            "rebate_rate": float(fee.get("rebate_rate") or 0),
            "taker_only_fee": bool(fee.get("taker_only_fee", True)),
        })
    con.execute("create table fee_stage (condition_id varchar, fee_rate double, fee_exponent bigint, rebate_rate double, taker_only_fee boolean)")
    con.executemany(
        "insert into fee_stage values (?, ?, ?, ?, ?)",
        [(r["condition_id"], r["fee_rate"], r["fee_exponent"], r["rebate_rate"], r["taker_only_fee"]) for r in fees],
    )
    log(f"stage fees {len(fees)} missing {missing_fee}")
    con.execute(f"""
        create table conditions as
        with stage as (
          select
            m.condition_id,
            regexp_replace(m.event_slug, '-(more-markets|exact-score|halftime-result|second-half-result|first-to-score|total-corners|player-props)$', '') fixture_id,
            m.event_slug,
            m.sport,
            epoch(m.start_time)::bigint kickoff,
            m.family,
            m.question,
            m.volume gamma_volume,
            f.fee_rate, f.fee_exponent, f.rebate_rate, f.taker_only_fee,
            'stage_a' source
          from '{MANIFEST}' m
          left join fee_stage f using (condition_id)
        ),
        wc as (
          select
            condition_id,
            event_slug fixture_id,
            event_slug,
            'fifwc' sport,
            epoch(strptime(kickoff, '%Y-%m-%dT%H:%M:%SZ'))::bigint kickoff,
            'moneyline' family,
            question,
            gamma_volume,
            fee_rate, fee_exponent, rebate_rate, taker_only_fee,
            'wc_moneyline' source
          from '{WC_MARKETS}'
        )
        select * from stage
        union all
        select * from wc
    """)
    overlap = con.execute("""
        select count(*) from (
          select condition_id from conditions where source='stage_a'
          intersect
          select condition_id from conditions where source='wc_moneyline'
        )
    """).fetchone()[0]
    if overlap:
        raise SystemExit("duplicate conditions")
    con.execute(f"copy conditions to '{TABLES / 'population_conditions.parquet'}' (format parquet, compression zstd)")
    log(con.execute("select count(*), count(distinct fixture_id), sum(fee_rate is null) from conditions").fetchone())

    token_path = TABLES / "population_wallet_token.parquet"
    token_done = TABLES / "wallet_token.done"
    if token_path.exists() and token_done.exists():
        log("wallet token exists, skipping scan")
    else:
        if token_path.exists():
            token_path.unlink()
        log("scanning fills, keeping repeated maker rows")
        con.execute(f"""
        copy (
          with raw as (
            select timestamp, proxy_wallet, condition_id, token_id, outcome_index, side, price, size, is_taker
            from read_parquet('{BROAD}', union_by_name=true)
            union all
            select timestamp, proxy_wallet, condition_id, token_id, outcome_index, side, price, size, is_taker
            from read_parquet('{WC}', union_by_name=true)
          ),
          idx as (
            select token_id, outcome_index, count(*) n
            from raw
            where outcome_index in (0, 1)
            group by 1, 2
          ),
          modal as (
            select token_id, outcome_index from (
              select token_id, outcome_index,
                     row_number() over (partition by token_id order by n desc, outcome_index) rn
              from idx
            ) where rn = 1
          ),
          priced as (
            select r.*, c.kickoff, c.fee_rate, c.fee_exponent, c.taker_only_fee, m.outcome_index modal_index
            from raw r
            join conditions c using (condition_id)
            left join modal m using (token_id)
          )
          select
            proxy_wallet,
            condition_id,
            token_id,
            any_value(modal_index) outcome_index,
            count(*) fills,
            sum(case when side = 'BUY' then size else 0 end) buy_shares,
            sum(case when side = 'SELL' then size else 0 end) sell_shares,
            sum(case when side = 'BUY' then price * size else 0 end) buy_notional,
            sum(case when side = 'SELL' then price * size else 0 end) sell_notional,
            sum(case when side = 'BUY' and not is_taker then price * size else 0 end) maker_buy_notional,
            sum(case when side = 'BUY' and is_taker then price * size else 0 end) taker_buy_notional,
            sum(case when not is_taker then price * size else 0 end) maker_notional,
            sum(price * size) traded_notional,
            sum(case
                  when is_taker or not taker_only_fee
                  then size * fee_rate * price * pow(greatest(1 - price, 0), fee_exponent)
                  else 0 end) taker_fee,
            min(timestamp) first_fill,
            max(timestamp) last_fill,
            sum(case when side = 'BUY' and timestamp < kickoff then price * size else 0 end) pre_buy_notional,
            sum(case when side = 'BUY' and timestamp >= kickoff then price * size else 0 end) live_buy_notional,
            sum(case when side = 'BUY' and price < 0.05 then price * size else 0 end) buy_lt_05,
            sum(case when side = 'BUY' and price >= 0.05 and price < 0.10 then price * size else 0 end) buy_05_10,
            sum(case when side = 'BUY' and price >= 0.10 and price < 0.25 then price * size else 0 end) buy_10_25,
            sum(case when side = 'BUY' and price >= 0.25 and price < 0.50 then price * size else 0 end) buy_25_50,
            sum(case when side = 'BUY' and price >= 0.50 and price < 0.75 then price * size else 0 end) buy_50_75,
            sum(case when side = 'BUY' and price >= 0.75 and price < 0.90 then price * size else 0 end) buy_75_90,
            sum(case when side = 'BUY' and price >= 0.90 then price * size else 0 end) buy_ge_90
          from priced
          group by 1, 2, 3
        ) to '{token_path}' (format parquet, compression zstd)
        """)
        token_done.write_text("ok\n")
    log(con.execute(f"""
        select count(*), count(distinct proxy_wallet), count(distinct condition_id),
               sum(outcome_index is null), sum(buy_notional), sum(taker_fee)
        from '{token_path}'
    """).fetchone())
    con.execute(f"""
        copy (
          with raw as (
            select timestamp, proxy_wallet, condition_id
            from read_parquet('{BROAD}', union_by_name=true)
            union all
            select timestamp, proxy_wallet, condition_id
            from read_parquet('{WC}', union_by_name=true)
          )
          select r.proxy_wallet, c.fixture_id,
                 strftime(to_timestamp(r.timestamp), '%Y-%m-%d') trade_day,
                 count(*) fills
          from raw r
          join conditions c using (condition_id)
          group by 1, 2, 3
        ) to '{TABLES / 'population_wallet_fixture_day.parquet'}' (format parquet, compression zstd)
    """)
    con.execute(f"""
        copy (
          with raw as (
            select timestamp, side, price, size
            from read_parquet('{BROAD}', union_by_name=true)
            union all
            select timestamp, side, price, size
            from read_parquet('{WC}', union_by_name=true)
          )
          select strftime(to_timestamp(timestamp), '%Y-%m') fill_month,
                 count(*) fills,
                 sum(case when side='BUY' then price*size else 0 end) buy_notional,
                 min(timestamp) min_ts, max(timestamp) max_ts
          from raw
          group by 1
          order by 1
        ) to '{TABLES / 'population_fill_month.parquet'}' (format parquet, compression zstd)
    """)
    log(con.execute(f"select * from '{TABLES / 'population_fill_month.parquet'}'").fetchall())
    log("build done")


if __name__ == "__main__":
    main()
