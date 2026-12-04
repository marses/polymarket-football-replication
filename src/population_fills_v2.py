"""Corrected non-World Cup tape.

Refetches every stage-A condition and keeps repeated maker fills.
The frozen files under data/raw/population_2026/fills are not modified.
World Cup moneylines are not downloaded again.

Uses population_fills.download_condition, which applies the existing
3-request-per-second limiter. Checkpointed per condition.
"""

from __future__ import annotations

import json
import shutil
import sys
import time
from pathlib import Path

def _repo_root() -> Path:
    here = Path(__file__).resolve()
    for candidate in [here, *here.parents]:
        if (candidate / "REPLICATION_ROOT").exists():
            return candidate
    raise RuntimeError("REPLICATION_ROOT marker not found")


import duckdb

sys.path.insert(0, str(Path(__file__).resolve().parent))
from population_fills import download_condition, log  # noqa: E402

ROOT = _repo_root()
FROZEN = ROOT / "data" / "raw" / "population_2026" / "fills"
PRIOR = ROOT / "data" / "audit" / "nonwc_raw_refetch"
DEST_DIR = ROOT / "data" / "raw" / "population_2026_v2" / "fills"


def write_raw(con: duckdb.DuckDBPyConnection, fills: list[dict], taker: list[dict], dest: Path) -> int:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".parquet.tmp")
    if tmp.exists():
        tmp.unlink()
    if not fills:
        con.execute(f"""
            copy (
              select
                null::bigint timestamp, null::varchar proxy_wallet, null::varchar condition_id,
                null::varchar token_id, null::varchar outcome, null::bigint outcome_index,
                null::varchar side, null::double price, null::double size,
                null::varchar transaction_hash, null::varchar event_slug, false is_taker
              where false
            ) to '{tmp}' (format parquet, compression zstd)
        """)
        tmp.replace(dest)
        return 0
    raw_path = dest.with_suffix(".jsonl.tmp")
    taker_path = dest.with_suffix(".taker.jsonl.tmp")
    with raw_path.open("w") as handle:
        for row in fills:
            handle.write(json.dumps(row) + "\n")
    with taker_path.open("w") as handle:
        for row in taker:
            handle.write(json.dumps(row) + "\n")
    taker_src = (
        f"read_ndjson('{taker_path}')"
        if taker
        else "(select ''::varchar transaction_hash, ''::varchar proxy_wallet, ''::varchar token_id, ''::varchar side, 0::double size, 0::double price where false)"
    )
    con.execute(f"""
        copy (
          with fills as (
            select *, round(size, 8) size_key, round(price, 8) price_key
            from read_ndjson('{raw_path}')
          ),
          taker as (
            select distinct transaction_hash, proxy_wallet, token_id, side,
              round(size, 8) size_key, round(price, 8) price_key
            from {taker_src}
          )
          select f.timestamp, f.proxy_wallet, f.condition_id, f.token_id, f.outcome, f.outcome_index,
                 f.side, f.price, f.size, f.transaction_hash, f.event_slug,
                 t.transaction_hash is not null as is_taker
          from fills f
          left join taker t
            on f.transaction_hash = t.transaction_hash
           and f.proxy_wallet = t.proxy_wallet
           and f.token_id = t.token_id
           and f.side = t.side
           and f.size_key = t.size_key
           and f.price_key = t.price_key
        ) to '{tmp}' (format parquet, compression zstd)
    """)
    raw_path.unlink(missing_ok=True)
    taker_path.unlink(missing_ok=True)
    tmp.replace(dest)
    return int(con.execute(f"select count(*) from '{dest}'").fetchone()[0])


def marker_body(old: dict, rows: int, taker_rows: int, stats: dict, source: str) -> dict:
    return {
        "condition_id": old["condition_id"],
        "event_slug": old.get("event_slug"),
        "sport": old.get("sport"),
        "family": old.get("family"),
        "volume": old.get("volume"),
        "start_time": old.get("start_time"),
        "fee": old.get("fee"),
        "stats": stats,
        "rows": rows,
        "taker_rows": taker_rows,
        "frozen_saved_rows": old.get("rows"),
        "frozen_raw_rows": (old.get("stats") or {}).get("fills", {}).get("rows"),
        "deduplicated": False,
        "source": source,
        "saved_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }


def seed_prior(old: dict, dest: Path, marker: Path) -> bool:
    cid = old["condition_id"]
    prev = PRIOR / f"{cid}.parquet"
    prev_done = PRIOR / f"{cid}.done.json"
    if not (prev.exists() and prev_done.exists()):
        return False
    info = json.loads(prev_done.read_text())
    expected = (old.get("stats") or {}).get("fills", {}).get("rows")
    if info.get("raw_rows") != expected:
        return False
    shutil.copy2(prev, dest)
    marker.write_text(json.dumps(marker_body(
        old, int(info["raw_rows"]), int(info.get("taker_rows_raw") or 0), info.get("stats") or {}, "prior_refetch"
    )))
    return True


def main() -> None:
    DEST_DIR.mkdir(parents=True, exist_ok=True)
    ids = sorted(p.name.replace(".done.json", "") for p in FROZEN.glob("*.done.json"))
    if len(ids) != 9817:
        log(f"warning frozen conditions {len(ids)} expected 9817")
    con = duckdb.connect()
    con.execute("set memory_limit='4GB'")
    seeded = skipped = downloaded = 0
    for i, cid in enumerate(ids, 1):
        dest = DEST_DIR / f"{cid}.parquet"
        marker = DEST_DIR / f"{cid}.done.json"
        old = json.loads((FROZEN / f"{cid}.done.json").read_text())
        if dest.exists() and marker.exists():
            skipped += 1
            continue
        if dest.exists() and not marker.exists():
            dest.unlink()
        if seed_prior(old, dest, marker):
            seeded += 1
            if seeded <= 5 or seeded % 25 == 0:
                log(f"seeded {seeded} {cid[:10]}")
            continue
        last = None
        for attempt in range(5):
            try:
                fills, taker, stats = download_condition(cid)
                rows = write_raw(con, fills, taker, dest)
                taker_n = int(con.execute(f"select coalesce(sum(is_taker::int), 0) from '{dest}'").fetchone()[0])
                marker.write_text(json.dumps(marker_body(old, rows, taker_n, stats, "refetch")))
                downloaded += 1
                done = skipped + seeded + downloaded
                if downloaded <= 20 or done % 25 == 0:
                    log(f"{done}/{len(ids)} {old.get('sport')} {old.get('family')} rows {rows} taker {taker_n} {old.get('event_slug')}")
                last = None
                break
            except Exception as exc:  # noqa: BLE001
                last = exc
                log(f"retry {attempt + 1} {cid[:10]} {exc}")
                time.sleep(min(60, 10 * (attempt + 1)))
        if last is not None:
            raise SystemExit(f"failed {cid}: {last}")
    log(f"finished skipped {skipped} seeded {seeded} downloaded {downloaded} total {len(ids)}")


if __name__ == "__main__":
    main()
