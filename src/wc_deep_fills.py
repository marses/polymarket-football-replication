"""Download the missing World Cup score-portfolio markets.

Uses the Stage A downloader. Skips every condition already present in the
World Cup moneyline tape or the 2026 fill tape. Does not download player
props, corners, or first-to-score.
"""

from __future__ import annotations

import json
import sys
import time
import urllib.parse
from pathlib import Path

def _repo_root() -> Path:
    here = Path(__file__).resolve()
    for candidate in [here, *here.parents]:
        if (candidate / "REPLICATION_ROOT").exists():
            return candidate
    raise RuntimeError("REPLICATION_ROOT marker not found")


import duckdb

sys.path.insert(0, str(Path(__file__).parent))
from population_fills import (  # noqa: E402
    download_condition,
    fee_for_event,
    get_json,
    log,
    write_parquet,
)

ROOT = _repo_root()
RAW = ROOT / "data" / "raw" / "population_2026"
DEEP = RAW / "wc_deep"
FILLS = DEEP / "fills"
GAMMA = "https://gamma-api.polymarket.com/events"

FAMILIES = (
    "totals",
    "spreads",
    "soccer_team_totals",
    "both_teams_to_score",
    "first_half_totals",
    "soccer_first_half_team_totals",
    "soccer_halftime_result",
    "second_half_totals",
    "soccer_second_half_team_totals",
    "soccer_second_half_result",
    "both_teams_to_score_first_half",
    "both_teams_to_score_second_half",
    "soccer_exact_score",
)


def local_ids(con: duckdb.DuckDBPyConnection) -> set[str]:
    wc = ROOT / "data" / "raw" / "wc"
    tape = {
        row[0]
        for row in con.execute(
            f"select distinct condition_id from read_parquet('{wc}/*.parquet')"
        ).fetchall()
    }
    stage = set()
    fills = RAW / "fills"
    for marker in fills.glob("*.done.json"):
        parquet = fills / f"{marker.stem.replace('.done', '')}"
        # marker is {condition}.done.json so stem is {condition}.done
        condition_id = marker.name[: -len(".done.json")]
        if (fills / f"{condition_id}.parquet").exists():
            stage.add(condition_id)
    log(f"local ids moneyline tape {len(tape)} stage-a files {len(stage)}")
    return tape | stage


def catalog_rows() -> list[dict]:
    path = RAW / "fifwc.markets.jsonl"
    rows = []
    for line in path.read_text().splitlines():
        row = json.loads(line)
        if row.get("sports_market_type") in FAMILIES:
            rows.append(row)
    return rows


def exact_score_rows() -> list[dict]:
    events = RAW / "fifwc.events.jsonl"
    slugs = []
    for line in events.read_text().splitlines():
        row = json.loads(line)
        if str(row.get("event_slug") or "").endswith("-exact-score"):
            slugs.append(row["event_slug"])
    out = []
    for index, slug in enumerate(slugs, start=1):
        payload = get_json(GAMMA + "?" + urllib.parse.urlencode({"slug": slug}))
        events_payload = payload if isinstance(payload, list) else []
        for event in events_payload:
            start = str(event.get("startTime") or "")
            for market in event.get("markets") or []:
                mtype = str(market.get("sportsMarketType") or "")
                if mtype != "soccer_exact_score":
                    continue
                out.append({
                    "sport": "fifwc",
                    "event_slug": slug,
                    "start_time": start,
                    "kind": "exact",
                    "condition_id": market.get("conditionId") or market.get("condition_id") or "",
                    "market_slug": market.get("slug") or "",
                    "sports_market_type": mtype,
                    "question": market.get("question") or "",
                    "volume": float(market.get("volume") or 0),
                })
        if index % 20 == 0:
            log(f"exact-score metadata {index}/{len(slugs)} conditions {len(out)}")
    return out


def build_manifest(con: duckdb.DuckDBPyConnection) -> None:
    path = DEEP / "manifest.parquet"
    DEEP.mkdir(parents=True, exist_ok=True)
    if path.exists():
        n = con.execute(f"select count(*) from '{path}'").fetchone()[0]
        log(f"wc deep manifest exists {n}")
        return
    have = local_ids(con)
    rows = catalog_rows() + exact_score_rows()
    missing = [row for row in rows if row.get("condition_id") and row["condition_id"] not in have]
    tmp = DEEP / "manifest.jsonl"
    with tmp.open("w") as handle:
        for row in missing:
            handle.write(json.dumps(row) + "\n")
    con.execute(f"""
        copy (
          select sport, event_slug, start_time, kind, condition_id, market_slug,
                 sports_market_type as family, question, volume
          from read_ndjson('{tmp}')
          order by volume desc
        ) to '{path}' (format parquet, compression zstd)
    """)
    log(f"manifest missing {len(missing)} of catalog-plus-exact {len(rows)}")


def main() -> None:
    manifest_only = "--manifest-only" in sys.argv
    FILLS.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    build_manifest(con)
    if manifest_only:
        path = DEEP / "manifest.parquet"
        print(con.execute(f"""
            select family, count(*) n, count(distinct event_slug) events, round(sum(volume)) vol
            from '{path}' group by 1 order by n desc
        """).fetchall())
        print("total", con.execute(f"select count(*), count(distinct condition_id) from '{path}'").fetchone())
        return
    path = str(DEEP / "manifest.parquet")
    rows = con.execute(f"""
        select condition_id, event_slug, family, volume, cast(start_time as varchar)
        from '{path}'
        order by volume desc
    """).fetchall()
    have = local_ids(con)
    done = 0
    for condition_id, event_slug, family, volume, start_time in rows:
        dest = FILLS / f"{condition_id}.parquet"
        marker = FILLS / f"{condition_id}.done.json"
        if condition_id in have or (dest.exists() and marker.exists()):
            done += 1
            continue
        fees = fee_for_event(event_slug)
        fills, taker, stats = download_condition(condition_id)
        info = write_parquet(con, fills, taker, dest)
        marker.write_text(json.dumps({
            "condition_id": condition_id,
            "event_slug": event_slug,
            "sport": "fifwc",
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
        if done <= 15 or done % 25 == 0:
            log(f"{done}/{len(rows)} {family} rows {info['rows']} taker {info['taker_rows']} {event_slug}")
    log(f"finished {done}")


if __name__ == "__main__":
    main()
