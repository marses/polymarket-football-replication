"""Stage A fill tape for the cross-sectional football study.

Universe, fixed before any wallet is scored:

- competitions: EPL, UCL, La Liga, Serie A, Ligue 1, Bundesliga, Europa League, World Cup
- kickoff from 2026-01-01 up to 2026-11-01
- Gamma volume at least $1,000
- families: all three moneylines, BTTS, the highest-volume totals market on
  that event, and the highest-volume spread on that event
- World Cup moneyline fills already in data/raw/wc are not downloaded again

No orders. No order-book history. One Data API cursor walk per condition,
then a taker-only walk. Checkpointed per condition.
"""

from __future__ import annotations

import json
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

def _repo_root() -> Path:
    here = Path(__file__).resolve()
    for candidate in [here, *here.parents]:
        if (candidate / "REPLICATION_ROOT").exists():
            return candidate
    raise RuntimeError("REPLICATION_ROOT marker not found")


import duckdb

ROOT = _repo_root()
RAW = ROOT / "data" / "raw" / "population_2026"
FILLS = RAW / "fills"
TRADES = "https://data-api.polymarket.com/v2/trades"
GAMMA = "https://gamma-api.polymarket.com/events"
SPORTS = ("epl", "ucl", "lal", "sea", "fl1", "bun", "uel", "fifwc")
REQUESTS_PER_SEC = 3.0

_next = 0.0


def log(msg: str) -> None:
    line = f"{time.strftime('%H:%M:%S')} {msg}"
    print(line, flush=True)


def pace() -> None:
    global _next
    now = time.monotonic()
    wait = _next - now
    if wait > 0:
        time.sleep(wait)
        now = time.monotonic()
    _next = now + 1.0 / REQUESTS_PER_SEC


def get_json(url: str):
    last = None
    for attempt in range(8):
        pace()
        try:
            req = urllib.request.Request(
                url,
                headers={"User-Agent": "population-fills/0.1", "Cache-Control": "no-cache"},
            )
            with urllib.request.urlopen(req, timeout=90) as resp:
                return json.load(resp)
        except urllib.error.HTTPError as exc:
            last = exc
            delay = min(60.0, 1.5 * (attempt + 1))
            if exc.code == 429:
                delay = float(exc.headers.get("Retry-After", 2)) + attempt
            elif 400 <= exc.code < 500:
                raise RuntimeError(f"http {exc.code} {url[:160]}") from exc
            log(f"http {exc.code} attempt {attempt + 1}")
            time.sleep(delay)
        except Exception as exc:  # noqa: BLE001
            last = exc
            log(f"request error attempt {attempt + 1}: {exc}")
            time.sleep(min(30.0, 1.5 * (attempt + 1)))
    raise RuntimeError(f"failed {url[:160]}: {last}")


def build_manifest(con: duckdb.DuckDBPyConnection) -> None:
    path = RAW / "stage_a_manifest.parquet"
    if path.exists():
        n = con.execute(f"select count(*) from '{path}'").fetchone()[0]
        log(f"manifest exists {n}")
        return
    wc = str(ROOT / "data" / "raw" / "wc")
    markets = str(RAW / "*.markets.jsonl")
    con.execute(f"""
        copy (
          with wc_ids as (
            select distinct condition_id from read_parquet('{wc}/*.parquet')
          ),
          m as (
            select * from read_ndjson('{markets}')
            where sport in {SPORTS}
              and start_time >= '2026-01-01'
              and start_time < '2026-11-01'
              and volume >= 1000
              and condition_id not in (select condition_id from wc_ids)
          ),
          ranked as (
            select *,
              row_number() over (
                partition by event_slug, sports_market_type
                order by volume desc
              ) as rn
            from m
            where sports_market_type in ('totals', 'spreads')
          )
          select sport, event_slug, start_time, kind, condition_id, market_slug,
                 sports_market_type as family, question, volume
          from m
          where sports_market_type in ('moneyline', 'both_teams_to_score')
          union all
          select sport, event_slug, start_time, kind, condition_id, market_slug,
                 sports_market_type, question, volume
          from ranked
          where rn = 1
          order by start_time, event_slug, family
        ) to '{path}' (format parquet, compression zstd)
    """)
    n = con.execute(f"select count(*), count(distinct event_slug) from '{path}'").fetchone()
    log(f"manifest conditions {n[0]} events {n[1]}")


def download_condition(condition_id: str) -> tuple[list[dict], list[dict], dict]:
    def walk(taker_only: bool) -> tuple[list[dict], dict]:
        rows: list[dict] = []
        cursor = None
        seen: set[str] = set()
        pages = 0
        anomaly = None
        while True:
            query = {
                "condition": condition_id,
                "limit": "1000",
                "taker_only": "true" if taker_only else "false",
                "filter_amount": "0",
                "_": str(time.time_ns()),
            }
            if cursor:
                query["cursor"] = cursor
            payload = get_json(TRADES + "?" + urllib.parse.urlencode(query))
            batch = payload.get("data")
            if not isinstance(batch, list):
                raise RuntimeError(f"no data list {condition_id}")
            for row in batch:
                rows.append({
                    "timestamp": int(row["timestamp"]),
                    "proxy_wallet": str(row["proxy_wallet"]),
                    "condition_id": str(row["condition_id"]),
                    "token_id": str(row["token_id"]),
                    "outcome": str(row.get("outcome") or ""),
                    "outcome_index": int(row["outcome_index"]),
                    "side": str(row["side"]),
                    "price": float(row["price"]),
                    "size": float(row["size"]),
                    "transaction_hash": str(row["transaction_hash"]),
                    "event_slug": str(row.get("event_slug") or ""),
                })
            pages += 1
            nxt = (payload.get("pagination") or {}).get("next_cursor")
            if not nxt:
                break
            if not batch:
                anomaly = "empty page with cursor"
                break
            if nxt in seen:
                anomaly = "repeated cursor"
                break
            seen.add(nxt)
            cursor = nxt
        return rows, {"pages": pages, "rows": len(rows), "anomaly": anomaly}

    fills, fill_stats = walk(False)
    taker, taker_stats = walk(True)
    return fills, taker, {"fills": fill_stats, "taker": taker_stats}


def write_parquet(con: duckdb.DuckDBPyConnection, fills: list[dict], taker: list[dict], dest: Path) -> dict:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not fills:
        con.execute(f"""
            copy (
              select
                null::bigint timestamp, null::varchar proxy_wallet, null::varchar condition_id,
                null::varchar token_id, null::varchar outcome, null::bigint outcome_index,
                null::varchar side, null::double price, null::double size,
                null::varchar transaction_hash, null::varchar event_slug, false is_taker
              where false
            ) to '{dest}' (format parquet, compression zstd)
        """)
        return {"rows": 0, "taker_rows": 0, "unmatched_taker": 0}
    tmp = dest.with_suffix(".jsonl.tmp")
    with tmp.open("w") as handle:
        for row in fills:
            handle.write(json.dumps(row) + "\n")
    taker_path = dest.with_suffix(".taker.jsonl.tmp")
    with taker_path.open("w") as handle:
        for row in taker:
            handle.write(json.dumps(row) + "\n")
    fill_src = f"read_ndjson('{tmp}')"
    taker_src = (
        f"read_ndjson('{taker_path}')"
        if taker
        else "(select ''::varchar transaction_hash, ''::varchar proxy_wallet, ''::varchar token_id, ''::varchar side, 0::double size, 0::double price where false)"
    )
    con.execute(f"""
        copy (
          with fills as (
            select
              timestamp, proxy_wallet, condition_id, token_id, outcome, outcome_index,
              side, price, size, transaction_hash, event_slug,
              round(size, 8) size_key,
              round(price, 8) price_key
            from {fill_src}
          ),
          taker as (
            select distinct transaction_hash, proxy_wallet, token_id, side,
              round(size, 8) size_key, round(price, 8) price_key
            from {taker_src}
          ),
          flagged as (
            select f.* exclude (size_key, price_key),
              t.transaction_hash is not null as is_taker,
              row_number() over (
                partition by f.transaction_hash, f.token_id, f.proxy_wallet, f.side,
                             f.timestamp, f.size_key, f.price_key
                order by f.timestamp
              ) as rn
            from fills f
            left join taker t
              on f.transaction_hash = t.transaction_hash
             and f.proxy_wallet = t.proxy_wallet
             and f.token_id = t.token_id
             and f.side = t.side
             and f.size_key = t.size_key
             and f.price_key = t.price_key
          )
          select * exclude (rn) from flagged where rn = 1
        ) to '{dest}' (format parquet, compression zstd)
    """)
    tmp.unlink(missing_ok=True)
    taker_path.unlink(missing_ok=True)
    rows, takers = con.execute(
        f"select count(*), coalesce(sum(is_taker::int), 0) from '{dest}'"
    ).fetchone()
    return {"rows": int(rows), "taker_rows": int(takers), "unmatched_taker": max(0, len(taker) - int(takers))}


def fee_for_event(slug: str) -> dict[str, dict]:
    cache = RAW / "fees" / f"{slug}.json"
    if cache.exists():
        return json.loads(cache.read_text())
    payload = get_json(GAMMA + "?" + urllib.parse.urlencode({"slug": slug}))
    events = payload if isinstance(payload, list) else []
    out: dict[str, dict] = {}
    for event in events:
        for market in event.get("markets") or []:
            cid = market.get("conditionId") or market.get("condition_id") or ""
            raw = market.get("feeSchedule") or market.get("fee_schedule") or {}
            if isinstance(raw, str):
                raw = json.loads(raw) if raw else {}
            out[cid] = {
                "fee_rate": float(raw.get("rate") or 0),
                "fee_exponent": int(raw.get("exponent") or 1),
                "rebate_rate": float(raw.get("rebateRate") or raw.get("rebate_rate") or 0),
                "taker_only_fee": bool(raw.get("takerOnly", raw.get("taker_only", True))),
            }
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(out))
    return out


def main() -> None:
    limit = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    FILLS.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    build_manifest(con)
    manifest = str(RAW / "stage_a_manifest.parquet")
    rows = con.execute(f"""
        select condition_id, event_slug, sport, family, volume, cast(start_time as varchar)
        from '{manifest}'
        order by volume desc
    """).fetchall()
    if limit:
        rows = rows[:limit]
        log(f"pilot {len(rows)}")
    done = 0
    for condition_id, event_slug, sport, family, volume, start_time in rows:
        dest = FILLS / f"{condition_id}.parquet"
        marker = FILLS / f"{condition_id}.done.json"
        if dest.exists() and marker.exists():
            done += 1
            continue
        fees = fee_for_event(event_slug)
        fills, taker, stats = download_condition(condition_id)
        info = write_parquet(con, fills, taker, dest)
        marker.write_text(json.dumps({
            "condition_id": condition_id,
            "event_slug": event_slug,
            "sport": sport,
            "family": family,
            "volume": volume,
            "start_time": str(start_time),
            "fee": fees.get(condition_id),
            "stats": stats,
            "rows": info["rows"],
            "taker_rows": info["taker_rows"],
            "saved_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }))
        done += 1
        if done <= 20 or done % 25 == 0 or limit:
            log(f"{done}/{len(rows)} {sport} {family} rows {info['rows']} taker {info['taker_rows']} {event_slug}")
    log(f"finished {done}")


if __name__ == "__main__":
    main()
