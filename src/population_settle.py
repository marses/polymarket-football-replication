"""Settlement payouts for the frozen broad universe.

Reads Gamma outcome prices for event slugs already in the Stage A manifest.
Does not download fills, new markets, or order books. World Cup moneylines
keep the resolution table from the earlier audited download.
"""

from __future__ import annotations

import json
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
CACHE = RAW / "settlement_events"
MANIFEST = RAW / "stage_a_manifest.parquet"
OUT = RAW / "settlement.parquet"
WC_MARKETS = ROOT / "data" / "processed" / "wc_markets.parquet"
REQUESTS_PER_SEC = 3.0
GAMMA = "https://gamma-api.polymarket.com/events"
RESOLUTIONS = "https://data-api.polymarket.com/v2/resolutions"

_next = 0.0


def log(msg: str) -> None:
    print(f"{time.strftime('%H:%M:%S')} {msg}", flush=True)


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
    for attempt in range(6):
        pace()
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "population-settle/0.1"})
            with urllib.request.urlopen(req, timeout=90) as resp:
                return json.load(resp)
        except urllib.error.HTTPError as exc:
            last = exc
            if exc.code == 404:
                return []
            if exc.code == 429:
                time.sleep(float(exc.headers.get("Retry-After", 2)) + attempt)
                continue
            if 400 <= exc.code < 500:
                raise RuntimeError(f"http {exc.code} {url[:180]}") from exc
            time.sleep(0.6 * (attempt + 1))
        except Exception as exc:  # noqa: BLE001
            last = exc
            time.sleep(0.6 * (attempt + 1))
    raise RuntimeError(f"failed {url[:180]}: {last}")


def as_list(value) -> list:
    if isinstance(value, list):
        return value
    if isinstance(value, str) and value:
        try:
            parsed = json.loads(value)
        except json.JSONDecodeError:
            return []
        return parsed if isinstance(parsed, list) else []
    return []


def snap(price: float) -> float | None:
    for target in (0.0, 0.5, 1.0):
        if abs(price - target) <= 0.005:
            return target
    return None


def classify(closed: bool, uma: str, prices: list) -> tuple[str, float | None, float | None]:
    try:
        nums = [float(x) for x in prices]
    except (TypeError, ValueError):
        nums = []
    if not closed or (uma or "").lower() != "resolved":
        return "unresolved", None, None
    if len(nums) != 2:
        return "ambiguous_outcomes", None, None
    left, right = snap(nums[0]), snap(nums[1])
    if left is None or right is None or abs((left + right) - 1) > 1e-9:
        return "ambiguous_price", None, None
    return "resolved", left, right


def compact_event(payload) -> dict:
    events = payload if isinstance(payload, list) else []
    markets = []
    if events:
        for market in events[0].get("markets") or []:
            markets.append({
                "condition_id": market.get("conditionId") or market.get("condition_id") or "",
                "closed": bool(market.get("closed")),
                "uma": market.get("umaResolutionStatus") or "",
                "prices": as_list(market.get("outcomePrices")),
                "tokens": as_list(market.get("clobTokenIds")),
                "outcomes": as_list(market.get("outcomes")),
            })
    return {"markets": markets}


def cached_event(slug: str) -> dict:
    path = CACHE / f"{slug}.json"
    if path.exists():
        return json.loads(path.read_text())
    payload = get_json(GAMMA + "?" + urllib.parse.urlencode({"slug": slug}))
    record = compact_event(payload)
    path.write_text(json.dumps(record))
    return record


def resolution_payout(condition_id: str) -> tuple[str, float | None, float | None]:
    payload = get_json(RESOLUTIONS + "?" + urllib.parse.urlencode({"condition": condition_id}))
    data = payload.get("data") if isinstance(payload, dict) else None
    if not data:
        return "missing", None, None
    item = data[0]
    if item.get("status") != "resolved":
        return "unresolved", None, None
    payouts = item.get("payouts")
    if isinstance(payouts, list) and len(payouts) >= 2:
        return "resolved", float(payouts[0]) / 1_000_000, float(payouts[1]) / 1_000_000
    price = item.get("price")
    if item.get("new_version_q") and price not in (None, "", "69"):
        text = str(price)
        # New questions report the first outcome on a 1e18 scale. "0" is zero.
        if text.isdigit() and len(text) > 2:
            left = int(text) / 10**18
        else:
            left = float(text)
        if 0 <= left <= 1:
            return "resolved", left, 1 - left
    return "ambiguous", None, None


def gate(con: duckdb.DuckDBPyConnection) -> None:
    rows = con.execute(f"""
        select condition_id, event_slug
        from '{MANIFEST}'
        qualify row_number() over (partition by sport, family order by volume desc) = 1
    """).fetchall()
    bad = 0
    for condition_id, slug in rows:
        event = cached_event(slug)
        found = next((m for m in event["markets"] if m["condition_id"] == condition_id), None)
        if not found:
            log(f"GATE missing in gamma {slug} {condition_id[:12]}")
            bad += 1
            continue
        status, left, right = classify(found["closed"], found["uma"], found["prices"])
        api_status, api_left, api_right = resolution_payout(condition_id)
        if status != api_status or (
            status == "resolved" and (abs(left - api_left) > 0.001 or abs(right - api_right) > 0.001)
        ):
            log(f"GATE mismatch {slug} gamma {status} {left} {right} api {api_status} {api_left} {api_right}")
            bad += 1
        else:
            log(f"GATE ok {slug} {status}")
    if bad:
        raise SystemExit(f"settlement gate failed {bad}")
    log(f"gate passed {len(rows)}")


def main() -> None:
    CACHE.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    gate(con)
    slugs = [r[0] for r in con.execute(f"select distinct event_slug from '{MANIFEST}' order by 1").fetchall()]
    log(f"events {len(slugs)}")
    for i, slug in enumerate(slugs, start=1):
        path = CACHE / f"{slug}.json"
        if path.exists():
            if i % 250 == 0:
                log(f"cached {i}/{len(slugs)}")
            continue
        record = compact_event(get_json(GAMMA + "?" + urllib.parse.urlencode({"slug": slug})))
        path.write_text(json.dumps(record))
        if i % 50 == 0:
            log(f"fetched {i}/{len(slugs)} {slug}")
    compile_table(con, slugs)
    log("settlement compiled")


def compile_table(con: duckdb.DuckDBPyConnection, slugs: list[str]) -> None:
    rows = []
    wanted = {
        r[0]
        for r in con.execute(f"select condition_id from '{MANIFEST}'").fetchall()
    }
    seen = set()
    for slug in slugs:
        record = json.loads((CACHE / f"{slug}.json").read_text())
        for market in record.get("markets") or []:
            cid = market.get("condition_id") or ""
            if cid not in wanted or cid in seen:
                continue
            seen.add(cid)
            status, left, right = classify(market.get("closed"), market.get("uma") or "", market.get("prices") or [])
            rows.append({
                "condition_id": cid,
                "status": status,
                "payout_0": left,
                "payout_1": right,
                "source": "gamma_outcome_prices",
                "token_0": (market.get("tokens") or [None, None])[0] if market.get("tokens") else None,
                "token_1": (market.get("tokens") or [None, None])[1] if len(market.get("tokens") or []) > 1 else None,
            })
    missing = wanted - seen
    log(f"gamma matched {len(seen)} missing {len(missing)}")
    wc = con.execute(f"""
        select condition_id, 'resolved' status, settlement_0 payout_0, settlement_1 payout_1,
               'wc_resolutions' source, null token_0, null token_1
        from '{WC_MARKETS}'
    """).fetchall()
    con.execute("create table settlement (condition_id varchar, status varchar, payout_0 double, payout_1 double, source varchar, token_0 varchar, token_1 varchar)")
    if rows:
        con.executemany("insert into settlement values (?, ?, ?, ?, ?, ?, ?)", [
            (r["condition_id"], r["status"], r["payout_0"], r["payout_1"], r["source"], r["token_0"], r["token_1"])
            for r in rows
        ])
    con.executemany("insert into settlement values (?, ?, ?, ?, ?, ?, ?)", wc)
    con.execute(f"copy settlement to '{OUT}' (format parquet, compression zstd)")
    summary = con.execute("""
        select source, status, count(*) n, sum(payout_0 is null) no_payout
        from settlement group by 1, 2 order by 1, 2
    """).fetchall()
    log(f"summary {summary}")
    if missing:
        (RAW / "settlement_missing.json").write_text(json.dumps(sorted(missing)))


if __name__ == "__main__":
    main()
