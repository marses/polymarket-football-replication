"""Catalog 2026 soccer fixture markets from Gamma. No trade downloads.

One page of events per request, checkpointed by series. Keeps condition ids
for fixture families used in the population study and only counts the rest.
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


ROOT = _repo_root()
OUT = ROOT / "data" / "raw" / "population_2026"
GAMMA = "https://gamma-api.polymarket.com/events"
SPORTS = "https://gamma-api.polymarket.com/sports"

# Liquid competitions with a Gamma series. Not the full 185-code soccer list.
SPORTS_KEEP = (
    "epl", "elc", "lal", "sea", "bun", "fl1", "mls", "ucl", "uel",
    "ere", "por", "mex", "bra", "arg", "tur", "fifwc", "efl", "col",
)

KEEP_TYPES = {
    "moneyline",
    "totals",
    "spreads",
    "both_teams_to_score",
    "both_teams_to_score_first_half",
    "both_teams_to_score_second_half",
    "first_half_totals",
    "second_half_totals",
    "soccer_halftime_result",
    "soccer_second_half_result",
    "soccer_team_totals",
    "soccer_first_half_team_totals",
    "soccer_second_half_team_totals",
    "first_half_spreads",
    "second_half_spreads",
}
FUTURE = ("winner", "champion", "relegation", "golden", "top-scorer", "futures", "award", "manager")
REQUESTS_PER_SEC = 2.0

_next = 0.0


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
            req = urllib.request.Request(url, headers={"User-Agent": "population-catalog/0.1"})
            with urllib.request.urlopen(req, timeout=90) as resp:
                return json.load(resp)
        except urllib.error.HTTPError as exc:
            last = exc
            if exc.code == 422:
                return []
            if exc.code == 429:
                time.sleep(float(exc.headers.get("Retry-After", 1)) + attempt)
                continue
            if 400 <= exc.code < 500:
                return []
            time.sleep(0.5 * (attempt + 1))
        except Exception as exc:  # noqa: BLE001
            last = exc
            time.sleep(0.5 * (attempt + 1))
    raise RuntimeError(last)


def kind_of(slug: str) -> str:
    low = slug.lower()
    if low.endswith("-more-markets") or "-more-markets" in low:
        return "more"
    if "exact-score" in low or low.endswith("-exact"):
        return "exact"
    if "player" in low or "prop" in low or "goalscorer" in low:
        return "props"
    if any(word in low for word in FUTURE):
        return "futures"
    return "fixture"


def num(value) -> float:
    try:
        return float(value or 0)
    except (TypeError, ValueError):
        return 0.0


def series_map() -> dict[str, str]:
    sports = get_json(SPORTS)
    out = {}
    for row in sports:
        code = str(row.get("sport") or "").lower()
        if code in SPORTS_KEEP and row.get("series"):
            out[code] = str(row["series"])
    return out


def catalog_series(sport: str, series_id: str) -> None:
    done = OUT / f"{sport}.done.json"
    if done.exists():
        print(f"skip {sport}", flush=True)
        return
    events_path = OUT / f"{sport}.events.jsonl"
    markets_path = OUT / f"{sport}.markets.jsonl"
    n_events = 0
    n_markets = 0
    offset = 0
    with events_path.open("w") as evf, markets_path.open("w") as mf:
        while offset <= 5000:
            query = urllib.parse.urlencode({
                "series_id": series_id,
                "limit": "100",
                "offset": str(offset),
            })
            batch = get_json(GAMMA + "?" + query)
            if not batch:
                break
            for event in batch:
                slug = str(event.get("slug") or "")
                start = str(event.get("startTime") or event.get("eventDate") or "")
                if "2026-" not in slug and not start.startswith("2026-"):
                    continue
                kind = kind_of(slug)
                markets = event.get("markets") or []
                keep = []
                for market in markets:
                    mtype = str(market.get("sportsMarketType") or "")
                    if mtype not in KEEP_TYPES:
                        continue
                    if kind in ("props", "exact", "futures"):
                        continue
                    keep.append(market)
                evf.write(json.dumps({
                    "sport": sport,
                    "series_id": series_id,
                    "event_slug": slug,
                    "title": event.get("title") or "",
                    "start_time": start,
                    "volume": num(event.get("volume")),
                    "closed": bool(event.get("closed")),
                    "kind": kind,
                    "n_markets": len(markets),
                    "n_keep": len(keep),
                }) + "\n")
                n_events += 1
                for market in keep:
                    mf.write(json.dumps({
                        "sport": sport,
                        "event_slug": slug,
                        "start_time": start,
                        "kind": kind,
                        "condition_id": market.get("conditionId") or market.get("condition_id") or "",
                        "market_slug": market.get("slug") or "",
                        "sports_market_type": market.get("sportsMarketType") or "",
                        "question": market.get("question") or "",
                        "volume": num(market.get("volume")),
                    }) + "\n")
                    n_markets += 1
            print(f"{sport} offset {offset} events {n_events} markets {n_markets}", flush=True)
            if len(batch) < 100:
                break
            offset += 100
    done.write_text(json.dumps({
        "sport": sport,
        "series_id": series_id,
        "events_2026": n_events,
        "kept_markets": n_markets,
        "saved_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }))
    print(f"done {sport} events {n_events} markets {n_markets}", flush=True)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    mapping = series_map()
    (OUT / "series.json").write_text(json.dumps(mapping, indent=2))
    missing = [code for code in SPORTS_KEEP if code not in mapping]
    if missing:
        print("missing series", missing, flush=True)
    for sport, series_id in mapping.items():
        catalog_series(sport, series_id)
    print("catalog complete", flush=True)


if __name__ == "__main__":
    main()
