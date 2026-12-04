"""90-minute and half-time scores for the 104 World Cup fixtures.

Reads Gamma settlements only. Does not download fills. A fixture is written
once, so the script can be resumed.
"""

from __future__ import annotations

import json
import time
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
RAW = ROOT / "data" / "raw"
OUT = RAW / "population_2026" / "wc_deep" / "score_states.jsonl"
GAMMA = "https://gamma-api.polymarket.com/events"
SUFFIXES = (
    "",
    "-halftime-result",
    "-second-half-result",
    "-more-markets",
    "-exact-score",
)

_next = 0.0


def pace() -> None:
    global _next
    now = time.monotonic()
    wait = _next - now
    if wait > 0:
        time.sleep(wait)
        now = time.monotonic()
    _next = now + 0.5


def get_event(slug: str) -> dict | None:
    url = GAMMA + "?" + urllib.parse.urlencode({"slug": slug})
    last = None
    for attempt in range(5):
        pace()
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "wc-scores/0.1"})
            with urllib.request.urlopen(req, timeout=60) as resp:
                payload = json.load(resp)
            if isinstance(payload, list) and payload:
                return payload[0]
            return None
        except Exception as exc:  # noqa: BLE001
            last = exc
            time.sleep(0.6 * (attempt + 1))
    raise RuntimeError(f"{slug}: {last}")


def yes_won(market: dict) -> bool | None:
    outcomes = market.get("outcomes")
    prices = market.get("outcomePrices")
    if isinstance(outcomes, str):
        outcomes = json.loads(outcomes)
    if isinstance(prices, str):
        prices = json.loads(prices)
    if not outcomes or not prices or len(outcomes) != len(prices):
        return None
    winning = [str(outcomes[i]) for i, price in enumerate(prices) if float(price) >= 0.99]
    if len(winning) != 1:
        return None
    name = winning[0].lower()
    if name in ("yes", "over"):
        return True
    if name in ("no", "under"):
        return False
    return None


def compact_market(market: dict) -> dict:
    outcomes = market.get("outcomes")
    prices = market.get("outcomePrices")
    if isinstance(outcomes, str):
        outcomes = json.loads(outcomes)
    if isinstance(prices, str):
        prices = json.loads(prices)
    return {
        "condition_id": market.get("conditionId") or "",
        "family": market.get("sportsMarketType") or "",
        "question": market.get("question") or "",
        "group": market.get("groupItemTitle") or "",
        "outcomes": outcomes,
        "prices": prices,
        "closed": bool(market.get("closed")),
        "closed_time": market.get("closedTime"),
        "yes_won": yes_won(market),
    }


def fixtures() -> list[str]:
    slugs = set()
    for path in (RAW / "wc").glob("*.parquet"):
        # filename is the moneyline event slug
        name = path.name.replace(".parquet", "")
        if name.startswith("fifwc-") and name.count("-") >= 4:
            slugs.add(name)
    return sorted(slugs)


def done_slugs() -> set[str]:
    if not OUT.exists():
        return set()
    slugs = set()
    for line in OUT.read_text().splitlines():
        if line.strip():
            slugs.add(json.loads(line)["fixture"])
    return slugs


def main() -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    have = done_slugs()
    slugs = fixtures()
    print(f"fixtures {len(slugs)} already {len(have)}", flush=True)
    with OUT.open("a") as handle:
        for index, slug in enumerate(slugs, start=1):
            if slug in have:
                continue
            events = {}
            markets = []
            for suffix in SUFFIXES:
                event = get_event(slug + suffix)
                if not event:
                    continue
                events[suffix or "moneyline"] = {
                    "slug": event.get("slug"),
                    "score": event.get("score"),
                    "start_time": event.get("startTime"),
                    "closed": event.get("closed"),
                    "closed_time": event.get("closedTime"),
                    "finished": event.get("finishedTimestamp"),
                    "ended": event.get("ended"),
                    "period": event.get("period"),
                    "title": event.get("title"),
                }
                for market in event.get("markets") or []:
                    markets.append(compact_market(market))
            handle.write(json.dumps({"fixture": slug, "events": events, "markets": markets}) + "\n")
            handle.flush()
            if index % 10 == 0:
                print(f"{index}/{len(slugs)} {slug}", flush=True)
    print("score metadata complete", flush=True)


if __name__ == "__main__":
    main()
