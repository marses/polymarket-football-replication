"""Restartable World Cup moneyline fill download from the Polymarket Data API.

Two passes per condition:
  taker_only=false, filter_amount=0  -> every wallet-side fill
  taker_only=true                     -> which of those fills were the taker

A fixture is skipped once data/raw/wc/{slug}.parquet and a matching done
marker exist. The pilot is validated before the remaining fixtures start.
"""

from __future__ import annotations

import calendar
import json
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

def _repo_root() -> Path:
    here = Path(__file__).resolve()
    for candidate in [here, *here.parents]:
        if (candidate / "REPLICATION_ROOT").exists():
            return candidate
    raise RuntimeError("REPLICATION_ROOT marker not found")


import polars as pl

ROOT = _repo_root()
MARKETS_JSON = ROOT / "data/processed/wc_moneylines.json"
RAW = ROOT / "data/raw/wc"
OUT = ROOT / "output"
TRADES = "https://data-api.polymarket.com/v2/trades"
RESOLUTIONS = "https://data-api.polymarket.com/v2/resolutions"
POSITIONS = "https://data-api.polymarket.com/v2/positions"

WORKERS = 3
REQUESTS_PER_SEC = 8
PILOT_SLUGS = [
    "fifwc-mex-rsa-2026-06-11",  # opener, already studied, fee 0.03
    "fifwc-sen-irq-2026-06-26",  # smallest group-stage book
    "fifwc-nld-swe-2026-06-20",  # median group-stage book
    "fifwc-ger-civ-2026-06-20",  # large group-stage book
    "fifwc-jor-arg-2026-06-27",  # small knockout
    "fifwc-bel-sen-2026-07-01",  # largest book, fee 0.03
    "fifwc-eng-arg-2026-07-15",  # semi-final, fee 0.05
]

_limiter = threading.Lock()
_next_request = 0.0
_print_lock = threading.Lock()


def log(msg: str) -> None:
    line = f"{time.strftime('%H:%M:%S')} {msg}"
    with _print_lock:
        print(line, flush=True)


def pace() -> None:
    global _next_request
    with _limiter:
        now = time.monotonic()
        wait = _next_request - now
        if wait > 0:
            _next_request += 1.0 / REQUESTS_PER_SEC
        else:
            wait = 0.0
            _next_request = now + 1.0 / REQUESTS_PER_SEC
    if wait > 0:
        time.sleep(wait)


def get_json(url: str) -> dict:
    last: Exception | None = None
    for attempt in range(8):
        pace()
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "wc-fills/0.1"})
            with urllib.request.urlopen(req, timeout=90) as resp:
                return json.load(resp)
        except urllib.error.HTTPError as exc:
            last = exc
            retry_after = exc.headers.get("Retry-After") if exc.headers else None
            if exc.code == 429 and retry_after:
                try:
                    delay = float(retry_after)
                except ValueError:
                    delay = 2.0
            elif exc.code in (429, 500, 502, 503, 504):
                delay = min(60.0, 1.5 * (attempt + 1))
            else:
                delay = min(30.0, 1.5 * (attempt + 1))
            log(f"http {exc.code} attempt {attempt + 1} sleep {delay:.1f}s")
            time.sleep(delay)
        except Exception as exc:  # noqa: BLE001
            last = exc
            delay = min(30.0, 1.5 * (attempt + 1))
            log(f"request error attempt {attempt + 1}: {exc}")
            time.sleep(delay)
    raise RuntimeError(f"failed {url[:180]}: {last}")


def load_events() -> dict[str, dict]:
    markets = json.loads(MARKETS_JSON.read_text())
    events: dict[str, dict] = {}
    for market in markets:
        fee = json.loads(market["fee_schedule"])
        slug = market["event_slug"]
        event = events.setdefault(
            slug,
            {
                "event_slug": slug,
                "event_id": str(market["event_id"]),
                "event_title": market["event_title"],
                "kickoff": market["kickoff"],
                "conditions": [],
            },
        )
        event["conditions"].append(
            {
                "condition_id": market["condition_id"],
                "question": market["question"],
                "group_item_title": market["group_item_title"],
                "volume": float(market["volume"] or 0),
                "fee_rate": float(fee["rate"]),
                "fee_exponent": int(fee["exponent"]),
                "rebate_rate": float(fee["rebateRate"]),
                "taker_only_fee": bool(fee["takerOnly"]),
                "closed_time": market.get("closed_time"),
                "gamma_outcomes": market.get("outcomes"),
            }
        )
    for event in events.values():
        if len(event["conditions"]) != 3:
            raise RuntimeError(f"{event['event_slug']} has {len(event['conditions'])} markets")
    return events


def download_condition(condition_id: str, taker_only: bool, event_slug: str) -> tuple[list[dict], dict]:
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
        }
        if cursor:
            query["cursor"] = cursor
        payload = get_json(TRADES + "?" + urllib.parse.urlencode(query))
        batch = payload.get("data")
        if not isinstance(batch, list):
            raise RuntimeError(f"no data list for {condition_id} taker_only={taker_only}")
        rows.extend(keep_row(row, event_slug) for row in batch)
        pages += 1
        nxt = (payload.get("pagination") or {}).get("next_cursor")
        if pages == 1 or pages % 40 == 0:
            log(
                f"  {'taker' if taker_only else 'fills'} {condition_id[:10]} "
                f"page {pages} rows {len(rows)}"
            )
        if not nxt:
            break
        if not batch:
            anomaly = "empty page while next_cursor was set"
            break
        if nxt in seen:
            anomaly = "repeated cursor"
            break
        seen.add(nxt)
        cursor = nxt
    return rows, {"pages": pages, "rows": len(rows), "anomaly": anomaly}


def keep_row(row: dict, event_slug: str) -> dict:
    return {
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
        "event_slug": event_slug,
    }


def fixture_paths(slug: str) -> tuple[Path, Path]:
    return RAW / f"{slug}.parquet", RAW / f"{slug}.done.json"


def already_done(slug: str) -> bool:
    parquet, marker = fixture_paths(slug)
    if not parquet.exists() or not marker.exists():
        return False
    meta = json.loads(marker.read_text())
    return meta.get("complete") is True and parquet.stat().st_size > 0


def download_fixture(event: dict) -> dict:
    slug = event["event_slug"]
    if already_done(slug):
        log(f"skip {slug}")
        return json.loads(fixture_paths(slug)[1].read_text())
    log(f"start {slug} {event['event_title']}")
    fills: list[dict] = []
    taker_rows: list[dict] = []
    page_stats = []
    anomalies = []
    for cond in event["conditions"]:
        cid = cond["condition_id"]
        both, both_stats = download_condition(cid, False, slug)
        taker, taker_stats = download_condition(cid, True, slug)
        page_stats.append({"condition_id": cid, "fills": both_stats, "taker": taker_stats})
        for stats in (both_stats, taker_stats):
            if stats["anomaly"]:
                anomalies.append(f"{cid}: {stats['anomaly']}")
        fills.extend(both)
        taker_rows.extend(taker)

    if not fills:
        raise RuntimeError(f"{slug} returned no fills")

    fills_df = pl.DataFrame(fills).with_columns(pl.col("size").round(6).alias("size_key"))
    taker_df = pl.DataFrame(taker_rows).with_columns(pl.col("size").round(6).alias("size_key"))
    keys = ["transaction_hash", "proxy_wallet", "token_id", "side", "size_key"]
    taker_keys = taker_df.select(keys).unique().with_columns(pl.lit(True).alias("is_taker"))
    joined = fills_df.join(taker_keys, on=keys, how="left").with_columns(
        pl.col("is_taker").fill_null(False)
    )
    unmatched = taker_keys.join(fills_df.select(keys).unique(), on=keys, how="anti").height
    duplicate_rows = joined.height - joined.select(keys + ["timestamp", "price"]).unique().height
    out = joined.drop("size_key")
    parquet, marker = fixture_paths(slug)
    tmp = parquet.with_suffix(".parquet.tmp")
    out.write_parquet(tmp, compression="zstd", compression_level=3)
    tmp.replace(parquet)
    meta = {
        "complete": True,
        "event_slug": slug,
        "event_title": event["event_title"],
        "kickoff": event["kickoff"],
        "rows": out.height,
        "taker_rows_raw": taker_df.height,
        "taker_flagged": int(out.filter(pl.col("is_taker")).height),
        "unmatched_taker_keys": unmatched,
        "duplicate_rows": duplicate_rows,
        "anomalies": anomalies,
        "pages": page_stats,
        "bytes": parquet.stat().st_size,
        "wallets": out["proxy_wallet"].n_unique(),
        "min_timestamp": int(out["timestamp"].min()),
        "max_timestamp": int(out["timestamp"].max()),
    }
    marker.write_text(json.dumps(meta))
    log(
        f"done {slug} rows {out.height} taker {meta['taker_flagged']} "
        f"unmatched {unmatched} dup {duplicate_rows} bytes {meta['bytes']}"
    )
    return meta


def fetch_resolutions(events: dict[str, dict]) -> pl.DataFrame:
    path = ROOT / "data/processed/wc_resolutions.parquet"
    if path.exists():
        cached = pl.read_parquet(path)
        wanted = {c["condition_id"] for e in events.values() for c in e["conditions"]}
        if set(cached["condition_id"].to_list()) >= wanted:
            log(f"resolutions cached {cached.height}")
            return cached
    rows = []
    conditions = [c for e in events.values() for c in e["conditions"]]
    log(f"fetching {len(conditions)} resolutions")

    def one(cond: dict) -> dict:
        url = RESOLUTIONS + "?" + urllib.parse.urlencode({"condition": cond["condition_id"]})
        payload = get_json(url)
        data = payload.get("data") or []
        if not data:
            raise RuntimeError(f"no resolution {cond['condition_id']}")
        item = data[0]
        payouts = item.get("payouts") or []
        return {
            "condition_id": cond["condition_id"],
            "event_slug": None,
            "status": item.get("status"),
            "resolved_at": item.get("resolved_at"),
            "payout_0": int(payouts[0]) if len(payouts) > 0 else None,
            "payout_1": int(payouts[1]) if len(payouts) > 1 else None,
        }

    # resolutions are few; keep them on the shared limiter, one at a time
    by_condition = {c["condition_id"]: c for e in events.values() for c in e["conditions"]}
    slug_of = {}
    for event in events.values():
        for cond in event["conditions"]:
            slug_of[cond["condition_id"]] = event["event_slug"]
    for i, cond in enumerate(by_condition.values(), start=1):
        row = one(cond)
        row["event_slug"] = slug_of[cond["condition_id"]]
        rows.append(row)
        if i % 40 == 0:
            log(f"  resolutions {i}/{len(by_condition)}")
    frame = pl.DataFrame(rows)
    frame.write_parquet(path, compression="zstd")
    return frame


def write_markets(events: dict[str, dict], resolutions: pl.DataFrame) -> pl.DataFrame:
    rows = []
    for event in events.values():
        for cond in event["conditions"]:
            rows.append(
                {
                    "event_slug": event["event_slug"],
                    "event_id": event["event_id"],
                    "event_title": event["event_title"],
                    "kickoff": event["kickoff"],
                    "condition_id": cond["condition_id"],
                    "question": cond["question"],
                    "outcome_name": cond["group_item_title"],
                    "gamma_volume": cond["volume"],
                    "fee_rate": cond["fee_rate"],
                    "fee_exponent": cond["fee_exponent"],
                    "rebate_rate": cond["rebate_rate"],
                    "taker_only_fee": cond["taker_only_fee"],
                    "closed_time": cond["closed_time"],
                }
            )
    markets = pl.DataFrame(rows).join(resolutions.drop("event_slug"), on="condition_id", how="left")
    markets = markets.with_columns(
        [
            (pl.col("payout_0") / 1_000_000).alias("settlement_0"),
            (pl.col("payout_1") / 1_000_000).alias("settlement_1"),
        ]
    )
    path = ROOT / "data/processed/wc_markets.parquet"
    markets.write_parquet(path, compression="zstd")
    return markets


def iso_to_unix(value: str) -> int:
    return calendar.timegm(time.strptime(value, "%Y-%m-%dT%H:%M:%SZ"))


def fixture_frame(slug: str) -> pl.DataFrame:
    return pl.read_parquet(RAW / f"{slug}.parquet")


def aggregate_pnl(frame: pl.DataFrame, markets: pl.DataFrame) -> pl.DataFrame:
    """Wallet x match P&L. Fee is the verified curve on taker rows only."""
    fee = markets.select(
        ["condition_id", "event_slug", "fee_rate", "fee_exponent", "rebate_rate", "kickoff"]
    )
    settlement = markets.select(
        [
            "condition_id",
            pl.col("settlement_0").alias("s0"),
            pl.col("settlement_1").alias("s1"),
        ]
    )
    df = frame.join(fee, on=["condition_id", "event_slug"], how="left").join(
        settlement, on="condition_id", how="left"
    )
    df = df.with_columns(
        [
            (pl.col("price") * pl.col("size")).alias("notional"),
            pl.when(pl.col("side") == "BUY").then(pl.col("size")).otherwise(0.0).alias("buy_shares"),
            pl.when(pl.col("side") == "SELL").then(pl.col("size")).otherwise(0.0).alias("sell_shares"),
            pl.when(pl.col("side") == "BUY")
            .then(pl.col("price") * pl.col("size"))
            .otherwise(0.0)
            .alias("buy_notional"),
            pl.when(pl.col("side") == "SELL")
            .then(pl.col("price") * pl.col("size"))
            .otherwise(0.0)
            .alias("sell_notional"),
            pl.when(pl.col("is_taker"))
            .then(
                pl.col("size")
                * pl.col("fee_rate")
                * pl.col("price")
                * (1 - pl.col("price")).pow(pl.col("fee_exponent"))
            )
            .otherwise(0.0)
            .alias("taker_fee"),
            pl.when(pl.col("outcome_index") == 0)
            .then(pl.col("s0"))
            .when(pl.col("outcome_index") == 1)
            .then(pl.col("s1"))
            .otherwise(None)
            .alias("settlement"),
        ]
    )
    token = df.group_by(["proxy_wallet", "event_slug", "condition_id", "outcome_index"]).agg(
        [
            pl.col("buy_shares").sum(),
            pl.col("sell_shares").sum(),
            pl.col("buy_notional").sum(),
            pl.col("sell_notional").sum(),
            pl.col("taker_fee").sum(),
            pl.col("notional").sum(),
            pl.col("settlement").first(),
            pl.col("rebate_rate").first(),
            pl.len().alias("fills"),
        ]
    )
    token = token.with_columns(
        [
            (pl.col("buy_shares") - pl.col("sell_shares")).alias("net_shares"),
        ]
    )
    token = token.with_columns(
        (
            pl.col("sell_notional")
            - pl.col("buy_notional")
            + pl.col("net_shares") * pl.col("settlement")
        ).alias("pnl_before_fees")
    )
    token = token.with_columns(
        (pl.col("pnl_before_fees") - pl.col("taker_fee")).alias("pnl_after_taker_fees")
    )
    # Unverified: rebateRate of the taker fee is treated as a pool, not a wallet credit.
    # A wallet-level estimate credits makers in the same transaction later, in the report.
    match = token.group_by(["proxy_wallet", "event_slug"]).agg(
        [
            pl.col("pnl_before_fees").sum(),
            pl.col("pnl_after_taker_fees").sum(),
            pl.col("taker_fee").sum(),
            pl.col("buy_notional").sum(),
            pl.col("sell_notional").sum(),
            pl.col("fills").sum(),
            (pl.col("taker_fee") * pl.col("rebate_rate")).sum().alias("rebate_pool_est"),
        ]
    )
    return match


def position_pnl(wallet: str, condition_ids: list[str]) -> float | None:
    """Sum unique token total_pnl. The same token is repeated across statuses."""
    seen: dict[str, float] = {}
    for condition_id in condition_ids:
        for status in ("CLOSED", "REDEEMABLE", "OPEN"):
            query = urllib.parse.urlencode(
                {
                    "user": wallet,
                    "condition": condition_id,
                    "status": status,
                    "limit": "500",
                }
            )
            try:
                payload = get_json(POSITIONS + "?" + query)
            except Exception as exc:  # noqa: BLE001
                log(f"positions failed {wallet[:10]} {status}: {exc}")
                return None
            data = payload.get("data") if isinstance(payload, dict) else payload
            if isinstance(payload, list):
                data = payload
            if not isinstance(data, list):
                return None
            for item in data:
                if str(item.get("condition_id") or "") != condition_id:
                    continue
                token = str(item.get("token_id") or "")
                if not token or token in seen:
                    continue
                seen[token] = float(item.get("total_pnl") or 0)
    return sum(seen.values())


def validate_pilot(events: dict[str, dict], markets: pl.DataFrame) -> dict:
    reports = []
    hard_fail = []
    for slug in PILOT_SLUGS:
        event = events[slug]
        meta = json.loads(fixture_paths(slug)[1].read_text())
        frame = fixture_frame(slug)
        kickoff = iso_to_unix(event["kickoff"])
        mkt = markets.filter(pl.col("event_slug") == slug)
        buy = frame.filter(pl.col("side") == "BUY").select((pl.col("price") * pl.col("size")).sum()).item()
        sell = frame.filter(pl.col("side") == "SELL").select((pl.col("price") * pl.col("size")).sum()).item()
        taker_n = int(frame.filter(pl.col("is_taker")).height)
        match = aggregate_pnl(frame, markets)
        gross = float(match["pnl_before_fees"].sum())
        after = float(match["pnl_after_taker_fees"].sum())
        fees = float(match["taker_fee"].sum())
        prices_bad = frame.filter((pl.col("price") < -1e-9) | (pl.col("price") > 1 + 1e-6)).height
        sizes_bad = frame.filter(pl.col("size") <= 0).height
        tx_bad = frame.filter(~pl.col("transaction_hash").str.contains(r"^0x[0-9a-fA-F]{64}$")).height
        conditions = set(frame["condition_id"].unique().to_list())
        expected = {c["condition_id"] for c in event["conditions"]}
        outcomes = {
            c: sorted(frame.filter(pl.col("condition_id") == c)["outcome_index"].unique().to_list())
            for c in expected
        }
        res_bad = mkt.filter(
            (pl.col("status") != "resolved")
            | (pl.col("payout_0") + pl.col("payout_1") != 1_000_000)
        ).height
        both_notional = (buy or 0) + (sell or 0)
        report = {
            "event_slug": slug,
            "title": event["event_title"],
            "markets": len(expected),
            "fill_rows": frame.height,
            "unique_wallets": frame["proxy_wallet"].n_unique(),
            "buy_notional": buy,
            "sell_notional": sell,
            "taker_observations": taker_n,
            "taker_share": taker_n / frame.height if frame.height else None,
            "parquet_bytes": meta["bytes"],
            "earliest": meta["min_timestamp"],
            "latest": meta["max_timestamp"],
            "kickoff": kickoff,
            "resolutions": mkt.select(["outcome_name", "resolved_at", "payout_0", "payout_1"]).to_dicts(),
            "pnl_before_fees": gross,
            "pnl_after_taker_fees": after,
            "taker_fees": fees,
            "unmatched_taker_keys": meta["unmatched_taker_keys"],
            "duplicate_rows": meta["duplicate_rows"],
            "anomalies": meta["anomalies"],
            "prices_bad": prices_bad,
            "sizes_bad": sizes_bad,
            "tx_bad": tx_bad,
            "missing_conditions": sorted(expected - conditions),
            "outcome_indexes": {k: v for k, v in outcomes.items()},
            "resolution_problems": res_bad,
            "pre_kickoff_fills": int(frame.filter(pl.col("timestamp") < kickoff).height),
            "post_kickoff_fills": int(frame.filter(pl.col("timestamp") >= kickoff).height),
        }
        reports.append(report)
        if expected - conditions:
            hard_fail.append(f"{slug} missing markets")
        if prices_bad or sizes_bad or tx_bad:
            hard_fail.append(f"{slug} bad price/size/tx")
        # Identical maker keys are repeated same-size maker orders in one
        # transaction, not replayed pages: taker rows stay unique, multiplicity
        # is often above 2, and the same rows were in the original Mexico tape
        # whose gross P&L still closed. Keep them.
        taker_frame = frame.filter(pl.col("is_taker"))
        taker_keys = ["transaction_hash", "proxy_wallet", "token_id", "side", "price", "size", "timestamp"]
        taker_dups = taker_frame.height - taker_frame.select(taker_keys).unique().height
        report["taker_duplicate_rows"] = taker_dups
        if taker_dups > max(5, 0.001 * max(1, taker_n)):
            hard_fail.append(f"{slug} taker duplicate rows {taker_dups}")
        if meta["duplicate_rows"] > 0.05 * frame.height:
            hard_fail.append(f"{slug} duplicate rate {meta['duplicate_rows'] / frame.height:.3f}")
        if meta["unmatched_taker_keys"] > max(5, 0.005 * meta["taker_rows_raw"]):
            hard_fail.append(f"{slug} unmatched taker keys {meta['unmatched_taker_keys']}")
        if meta["anomalies"]:
            hard_fail.append(f"{slug} pagination {meta['anomalies']}")
        if res_bad:
            hard_fail.append(f"{slug} resolution")
        if report["post_kickoff_fills"] == 0:
            hard_fail.append(f"{slug} no fills after kickoff")
        share = report["taker_share"] or 0
        if meta["taker_rows_raw"] == 0 or not 0.02 <= share <= 0.98:
            hard_fail.append(f"{slug} taker share {share}")
        if abs(gross) > max(1000.0, 0.0005 * both_notional):
            hard_fail.append(f"{slug} gross residual {gross:.0f} vs notional {both_notional:.0f}")
        if any(v != [0, 1] for v in outcomes.values()):
            hard_fail.append(f"{slug} outcome indexes {outcomes}")
    if reports[0]["pre_kickoff_fills"] == 0:
        hard_fail.append("Mexico has no pre-tournament fills")

    comparisons = compare_wallets(events, markets)
    bad = []
    for row in comparisons:
        if row.get("api_pnl") is None:
            continue
        tol = max(25.0, 0.002 * row["buy_notional"], 0.01 * abs(row["api_pnl"]))
        row["tolerance"] = tol
        row["within_tolerance"] = abs(row["gap"]) <= tol
        if not row["within_tolerance"]:
            bad.append(row)
    comparable = [r for r in comparisons if r.get("api_pnl") is not None]
    if len(comparable) < 8:
        hard_fail.append(f"only {len(comparable)} position comparisons")
    if len(bad) >= max(3, 0.4 * max(1, len(comparable))):
        hard_fail.append(f"{len(bad)} wallets outside fee/dust tolerance")

    result = {
        "fixtures": reports,
        "wallet_comparisons": comparisons,
        "hard_fail": hard_fail,
        "passed": not hard_fail,
    }
    path = OUT / "pilot_validation.json"
    path.write_text(json.dumps(result, indent=2, default=str))
    log(f"pilot validation passed={result['passed']} fails={hard_fail}")
    return result


def compare_wallets(events: dict[str, dict], markets: pl.DataFrame) -> list[dict]:
    """Wallets chosen from each pilot fixture by size and role. Nothing is stored in this file."""
    rows = []
    for slug in PILOT_SLUGS:
        frame = fixture_frame(slug)
        match = aggregate_pnl(frame, markets)
        candidates = match.filter(pl.col("buy_notional") > 2000).sort("taker_fee", descending=True)
        picks = []
        if candidates.height:
            picks.append((candidates["proxy_wallet"][0], "heavy_taker"))
        makers = match.filter((pl.col("taker_fee") == 0) & (pl.col("buy_notional") > 2000))
        if makers.height:
            picks.append((makers.sort(pl.col("pnl_before_fees").abs(), descending=True)["proxy_wallet"][0], "maker"))
        flat = match.filter((pl.col("buy_notional") > 5000) & (pl.col("sell_notional") > 1000))
        if flat.height:
            picks.append((flat.sort("buy_notional", descending=True)["proxy_wallet"][0], "active"))
        seen = set()
        for wallet, kind in picks:
            if wallet in seen:
                continue
            seen.add(wallet)
            rows.append(compare_one(events, markets, slug, wallet, kind))
    return rows


def compare_one(events, markets, slug, wallet, kind) -> dict:
    condition_ids = [c["condition_id"] for c in events[slug]["conditions"]]
    frame = fixture_frame(slug).filter(pl.col("proxy_wallet") == wallet)
    match = aggregate_pnl(frame, markets)
    ours = float(match["pnl_after_taker_fees"].sum()) if match.height else 0.0
    gross = float(match["pnl_before_fees"].sum()) if match.height else 0.0
    fees = float(match["taker_fee"].sum()) if match.height else 0.0
    buy = float(match["buy_notional"].sum()) if match.height else 0.0
    api = position_pnl(wallet, condition_ids)
    gap = None if api is None else ours - api
    log(f"compare {slug[-14:]} {kind} {wallet[:10]} ours {ours:.1f} api {api} gap {gap}")
    return {
        "event_slug": slug,
        "wallet": wallet,
        "kind": kind,
        "pnl_before_fees": gross,
        "pnl_after_taker_fees": ours,
        "taker_fee": fees,
        "buy_notional": buy,
        "api_pnl": api,
        "gap": gap,
    }


def run_slugs(events: dict[str, dict], slugs: list[str]) -> None:
    pending = [events[s] for s in slugs]
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        futures = {pool.submit(download_fixture, event): event["event_slug"] for event in pending}
        errors: list[str] = []
        for future in as_completed(futures):
            slug = futures[future]
            try:
                future.result()
            except Exception as exc:  # noqa: BLE001
                errors.append(f"{slug}: {exc}")
                log(f"FAILED {slug}: {exc}")
            else:
                log(f"finished worker {slug}")
        if errors:
            raise RuntimeError("fixture failures: " + "; ".join(errors[:8]))


def main() -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    events = load_events()
    if len(events) != 104:
        raise RuntimeError(f"expected 104 fixtures, found {len(events)}")
    resolutions = fetch_resolutions(events)
    markets = write_markets(events, resolutions)
    unresolved = markets.filter(pl.col("status") != "resolved").height
    if unresolved:
        raise RuntimeError(f"{unresolved} markets are not resolved")
    bad_payout = markets.filter(pl.col("payout_0") + pl.col("payout_1") != 1_000_000).height
    if bad_payout:
        raise RuntimeError(f"{bad_payout} markets do not pay exactly 1")

    log(f"pilot fixtures {len(PILOT_SLUGS)}")
    run_slugs(events, PILOT_SLUGS)
    validation = validate_pilot(events, markets)
    if not validation["passed"]:
        log("PILOT FAILED, not downloading the rest")
        raise SystemExit(2)

    rest = [slug for slug in events if slug not in PILOT_SLUGS]
    log(f"pilot passed, downloading remaining {len(rest)} fixtures")
    run_slugs(events, rest)
    missing = [slug for slug in events if not already_done(slug)]
    if missing:
        raise RuntimeError(f"incomplete fixtures: {missing[:10]}")
    log("all 104 fixtures downloaded")
    from report_pnl import main as report_main

    report_main()


if __name__ == "__main__":
    main()
