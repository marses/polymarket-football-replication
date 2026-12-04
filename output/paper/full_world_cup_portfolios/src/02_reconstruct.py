"""Reconstruct the six accounts on every archived World Cup fixture.

Primary profit is before fees. A modelled taker fee is stored separately and is
not treated as an observed fee.
"""
from __future__ import annotations

import json
import sys
import time
from collections import defaultdict, deque
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (  # noqa: E402
    ACCOUNTS,
    BTTS,
    DATA,
    FULL_TIME,
    HALF,
    OFF_GRID,
    OUT,
    PRIOR_TWENTY,
    TABLES,
    WC,
    WC_ML,
    ensure,
    write_json,
)
from payoff import GRID, outcome0_wins, parse_exact, win_vector  # noqa: E402

VERSIONS = {
    "moneyline": {"moneyline"},
    "moneyline_totals": {"moneyline", "totals"},
    "moneyline_spreads": {"moneyline", "spreads"},
    "moneyline_btts_team": {"moneyline", "both_teams_to_score", "soccer_team_totals"},
    "moneyline_exact": {"moneyline", "soccer_exact_score"},
    "complete": set(FULL_TIME),
}


def stage_of(day: str) -> str:
    if day <= "2026-06-27":
        return "group"
    if day <= "2026-07-03":
        return "round of 32"
    if day <= "2026-07-07":
        return "round of 16"
    if day <= "2026-07-11":
        return "quarter-final"
    if day <= "2026-07-15":
        return "semi-final"
    if day <= "2026-07-18":
        return "third-place"
    return "final"


def load_catalog() -> dict:
    out = {}
    for line in (WC / "score_states.jsonl").read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        home, away = row["events"]["moneyline"]["title"].split(" vs. ")
        day = "-".join(row["fixture"].rsplit("-", 3)[-3:])
        listed = set()
        winner = None
        any_other = False
        for market in row["markets"]:
            if market["family"] != "soccer_exact_score":
                continue
            if "any other" in (market.get("group") or "").lower():
                any_other = any_other or market.get("yes_won") is True
                continue
            parsed = parse_exact(market.get("group") or "", home, away)
            if parsed:
                listed.add(parsed)
                if market.get("yes_won") is True:
                    winner = parsed
        string = (row["events"]["moneyline"].get("score") or "").split("-")
        string_score = (int(string[0]), int(string[1])) if len(string) == 2 and string[0].isdigit() else None
        start = pd.Timestamp(row["events"]["moneyline"]["start_time"])
        finished = row["events"]["moneyline"].get("finished")
        closes = [int(pd.Timestamp(m["closed_time"]).timestamp()) for m in row["markets"] if m.get("closed_time")]
        out[row["fixture"]] = {
            "home": home,
            "away": away,
            "day": day,
            "stage": stage_of(day),
            "knockout": stage_of(day) != "group",
            "listed": listed,
            "winner": winner,
            "any_other": any_other,
            "string_score": string_score,
            "check_score": winner if winner is not None else (string_score if any_other else None),
            "start_ts": int(start.timestamp()),
            "finished_ts": int(pd.Timestamp(finished).timestamp()) if finished else None,
            "close_ts": max(closes) if closes else None,
            "markets": row["markets"],
            "families_available": sorted({m["family"] for m in row["markets"]}),
        }
    return out


def load_fees(catalog: dict) -> dict[str, tuple[float, int]]:
    fees: dict[str, tuple[float, int]] = {}
    stored = pd.read_parquet(DATA / "condition_fees.parquet")
    for row in stored.itertuples(index=False):
        if pd.notna(row.fee_rate):
            fees[row.condition_id] = (float(row.fee_rate), int(row.fee_exponent or 1))
    extra = duckdb.execute("""
        select condition_id, fee_rate, fee_exponent
        from 'output/tables_v2/population_conditions.parquet'
        where sport = 'fifwc' and fee_rate is not null
    """).fetchdf()
    for row in extra.itertuples(index=False):
        fees.setdefault(row.condition_id, (float(row.fee_rate), int(row.fee_exponent or 1)))
    return fees


def extract(accounts: pd.DataFrame, catalog: dict) -> pd.DataFrame:
    path = DATA / "fills.parquet"
    if path.exists():
        return pd.read_parquet(path)
    print("extracting fills", flush=True)
    t0 = time.time()
    con = duckdb.connect()
    con.execute("set memory_limit='6GB'")
    con.execute("set threads=4")
    con.register("acc", accounts)
    btts_ids = []
    cond_fix = []
    for fixture, info in catalog.items():
        for market in info["markets"]:
            cond_fix.append((market["condition_id"], fixture, market["family"]))
            if market["family"] in ("both_teams_to_score", "both_teams_to_score_first_half", "both_teams_to_score_second_half"):
                btts_ids.append(market["condition_id"])
    btts_files = []
    for cid in sorted(set(btts_ids)):
        btts_files.extend(str(p) for p in BTTS.glob(cid + "*.parquet"))
    con.register("bfiles", pd.DataFrame({"path": btts_files}))
    con.register("cmap", pd.DataFrame(cond_fix, columns=["condition_id", "fixture", "family"]))
    frame = con.execute(f"""
        with deep as (
          select timestamp, proxy_wallet, condition_id, token_id, outcome, outcome_index,
                 side, price, size, transaction_hash, event_slug, is_taker,
                 regexp_replace(event_slug,
                   '-(exact-score|more-markets|halftime-result|second-half-result)$', '') fixture
          from read_parquet('{WC / "fills" / "*.parquet"}', union_by_name=true)
        ),
        ml as (
          select timestamp, proxy_wallet, condition_id, token_id, outcome, outcome_index,
                 side, price, size, transaction_hash, event_slug, is_taker, event_slug fixture
          from read_parquet('{WC_ML / "*.parquet"}', union_by_name=true)
        ),
        btts as (
          select timestamp, proxy_wallet, condition_id, token_id, outcome, outcome_index,
                 side, price, size, transaction_hash, event_slug, is_taker
          from read_parquet(?, union_by_name=true)
        )
        select a.account, u.*
        from (
          select * from deep
          union all
          select * from ml
          union all
          select b.*, c.fixture from btts b join cmap c on c.condition_id = b.condition_id
        ) u
        join acc a on a.proxy_wallet = u.proxy_wallet
    """, [btts_files]).fetchdf()
    frame = frame.drop_duplicates(
        ["account", "condition_id", "token_id", "timestamp", "side", "price", "size", "transaction_hash"]
    )
    frame.to_parquet(path, index=False)
    print(f"fills {len(frame):,} in {time.time()-t0:.0f}s", flush=True)
    return frame


def vectors_for(info: dict) -> dict[str, np.ndarray]:
    out = {}
    for market in info["markets"]:
        vector = win_vector(market, info["home"], info["away"], info["listed"])
        if vector is not None:
            out[market["condition_id"]] = vector
    return out


def summarise(profit: np.ndarray, net_cost: float) -> dict:
    worst_i = int(np.argmin(profit))
    best_i = int(np.argmax(profit))
    return {
        "worst": float(profit[worst_i]),
        "best": float(profit[best_i]),
        "worst_home": int(worst_i // GRID),
        "worst_away": int(worst_i % GRID),
        "best_home": int(best_i // GRID),
        "best_away": int(best_i % GRID),
        "p25": float(np.quantile(profit, 0.25)),
        "p50": float(np.quantile(profit, 0.50)),
        "p75": float(np.quantile(profit, 0.75)),
        "positive_states": int((profit > 1).sum()),
        "n_states": int(profit.size),
        "positive_share_unweighted": float((profit > 1).mean()),
        "worst_over_cost": float(profit[worst_i] / net_cost) if net_cost > 1 else None,
        "net_cost": float(net_cost),
    }


def book_profit(held, wins, markets, fams) -> tuple[np.ndarray, float]:
    payout = np.zeros(GRID * GRID)
    buy = sell = 0.0
    for (cid, oidx), slot in held.items():
        market = markets.get(cid)
        if market is None or market["family"] not in fams:
            continue
        buy += slot["buy"]
        sell += slot["sell"]
        shares = slot["shares"]
        if abs(shares) < 1e-8 or cid not in wins:
            continue
        bit = wins[cid]
        pay = bit if oidx == 0 else 1.0 - bit
        payout += shares * pay
    return payout - (buy - sell), buy - sell


def snapshots(records, held_template, wins, markets, info) -> list[dict]:
    times = [("before_kickoff", info["start_ts"] - 1), ("kickoff", info["start_ts"]),
             ("kickoff_plus_60m", info["start_ts"] + 3600)]
    if info["finished_ts"]:
        times.append(("platform_finished", info["finished_ts"]))
    if info["close_ts"]:
        times.append(("market_close", info["close_ts"]))
    times = sorted(times, key=lambda kv: kv[1])
    held = defaultdict(lambda: {"shares": 0.0, "buy": 0.0, "sell": 0.0})
    pointer = 0
    rows = []
    all_buy = all_sell = 0.0
    for label, ts in times:
        while pointer < len(records) and int(records[pointer]["timestamp"]) <= ts:
            row = records[pointer]
            pointer += 1
            key = (row["condition_id"], int(row["outcome_index"]))
            cash = float(row["price"]) * float(row["size"])
            if row["side"] == "BUY":
                held[key]["shares"] += float(row["size"])
                held[key]["buy"] += cash
                all_buy += cash
            else:
                held[key]["shares"] -= float(row["size"])
                held[key]["sell"] += cash
                all_sell += cash
        profit, net = book_profit(held, wins, markets, set(FULL_TIME))
        stats = summarise(profit, net)
        families = sorted({
            markets[cid]["family"] for (cid, _), slot in held.items()
            if abs(slot["shares"]) > 1 and cid in markets
        })
        rows.append({
            "snapshot": label,
            "timestamp": ts,
            "gross_buy": all_buy,
            "sales_proceeds": all_sell,
            "net_cost_all": all_buy - all_sell,
            "ft_net_cost": net,
            "conditions_held": len({cid for (cid, _), slot in held.items() if abs(slot["shares"]) > 1}),
            "families": ",".join(families),
            "worst": stats["worst"],
            "best": stats["best"],
            "positive_share_unweighted": stats["positive_share_unweighted"],
            "worst_over_cost": stats["worst_over_cost"],
        })
    return rows


def capital_events(records, markets, info) -> list[tuple]:
    """FIFO acquisition-cost events. Remaining cost is released on two clocks."""
    lots = defaultdict(deque)
    last = int(records[-1]["timestamp"]) if records else info["start_ts"]
    events = []
    for row in records:
        key = (row["condition_id"], int(row["outcome_index"]))
        size = float(row["size"])
        cash = float(row["price"]) * size
        family = markets.get(row["condition_id"], {}).get("family") or "unmapped"
        ts = int(row["timestamp"])
        last = max(last, ts)
        if row["side"] == "BUY":
            lots[key].append([size, cash, family])
            events.append((ts, cash, family, "acquire"))
            continue
        remain = size
        while remain > 1e-9 and lots[key]:
            lot = lots[key][0]
            take = min(remain, lot[0])
            frac = take / lot[0] if lot[0] else 0
            events.append((ts, -lot[1] * frac, lot[2], "sell"))
            lot[0] -= take
            lot[1] -= lot[1] * frac
            remain -= take
            if lot[0] <= 1e-9:
                lots[key].popleft()
    paper = max(info["start_ts"] + 4 * 3600, last + 3600)
    finished = info["finished_ts"] if info["finished_ts"] else paper
    for queue in lots.values():
        for shares, cost, family in queue:
            if cost > 1e-8:
                events.append((paper, -cost, family, "release_paper"))
                events.append((finished, -cost, family, "release_finished"))
    return events


def process(account: str, fixture: str, book: pd.DataFrame, info: dict, wins, fees, markets) -> dict:
    records = book.sort_values(["timestamp", "transaction_hash"]).to_dict("records")
    held = defaultdict(lambda: {"shares": 0.0, "buy": 0.0, "sell": 0.0})
    buy = sell = settle = 0.0
    taker_buy = 0.0
    modelled_fee = 0.0
    taker_notional = 0.0
    unrated_taker = 0.0
    excess_shares = 0.0
    excess_proceeds = 0.0
    by_family = defaultdict(lambda: {"buy": 0.0, "sell": 0.0, "settle": 0.0})
    running = defaultdict(float)
    for row in records:
        cid = row["condition_id"]
        oidx = int(row["outcome_index"])
        size = float(row["size"])
        cash = float(row["price"]) * size
        market = markets.get(cid)
        family = market["family"] if market else "unmapped"
        key = (cid, oidx)
        if row["side"] == "BUY":
            held[key]["shares"] += size
            held[key]["buy"] += cash
            buy += cash
            by_family[family]["buy"] += cash
            running[key] += size
            if bool(row["is_taker"]):
                taker_buy += cash
                taker_notional += cash
                rate = fees.get(cid)
                if rate is None:
                    unrated_taker += cash
                else:
                    modelled_fee += size * rate[0] * float(row["price"]) * max(1 - float(row["price"]), 0) ** rate[1]
        else:
            held[key]["shares"] -= size
            held[key]["sell"] += cash
            sell += cash
            by_family[family]["sell"] += cash
            if running[key] + 1e-8 < size:
                excess_shares += size - max(running[key], 0)
                excess_proceeds += cash * ((size - max(running[key], 0)) / size if size else 0)
            running[key] -= size
            if bool(row["is_taker"]):
                taker_notional += cash
                rate = fees.get(cid)
                if rate is None:
                    unrated_taker += cash
                else:
                    modelled_fee += size * rate[0] * float(row["price"]) * max(1 - float(row["price"]), 0) ** rate[1]
    for (cid, oidx), slot in held.items():
        market = markets.get(cid)
        family = market["family"] if market else "unmapped"
        prices = (market or {}).get("prices") or []
        if market is not None and oidx < len(prices):
            payout = slot["shares"] * float(prices[oidx])
            settle += payout
            by_family[family]["settle"] += payout
    actual = sell + settle - buy
    ft_buy = sum(v["buy"] for f, v in by_family.items() if f in FULL_TIME)
    ft_sell = sum(v["sell"] for f, v in by_family.items() if f in FULL_TIME)
    ft_settle = sum(v["settle"] for f, v in by_family.items() if f in FULL_TIME)
    half_pnl = sum(v["sell"] + v["settle"] - v["buy"] for f, v in by_family.items() if f in HALF)
    off_pnl = sum(v["sell"] + v["settle"] - v["buy"] for f, v in by_family.items() if f in OFF_GRID)
    profit, net = book_profit(held, wins, markets, set(FULL_TIME))
    stats = summarise(profit, net)
    grid_at = None
    if info["check_score"] is not None and max(info["check_score"]) <= 20:
        h, a = info["check_score"]
        grid_at = float(profit[h * GRID + a])
    ft_pnl = ft_sell + ft_settle - ft_buy
    ablations = []
    versions = dict(VERSIONS)
    for fam in sorted(FULL_TIME):
        versions[f"without_{fam}"] = set(FULL_TIME) - {fam}
    complete, _ = book_profit(held, wins, markets, set(FULL_TIME))
    for name, fams in versions.items():
        vec, cost = book_profit(held, wins, markets, fams)
        st = summarise(vec, cost)
        ablations.append({
            "account": account,
            "fixture": fixture,
            "version": name,
            **st,
            "worst_minus_complete": st["worst"] - float(np.min(complete)),
            "states_better_than_complete": int((vec > complete + 1).sum()),
            "states_worse_than_complete": int((vec < complete - 1).sum()),
        })
    both = 0
    by_c = defaultdict(set)
    for (cid, oidx), slot in held.items():
        if slot["shares"] > 1:
            by_c[cid].add(oidx)
    both = sum(1 for idxs in by_c.values() if len(idxs) >= 2)
    return {
        "summary": {
            "account": account,
            "fixture": fixture,
            "day": info["day"],
            "stage": info["stage"],
            "knockout": info["knockout"],
            "traded": 1,
            "fills": len(records),
            "conditions": len({r["condition_id"] for r in records}),
            "families_available": ",".join(info["families_available"]),
            "families_traded": ",".join(sorted(by_family)),
            "buy_cost": buy,
            "sell_proceeds": sell,
            "settlement": settle,
            "actual_pnl_before_fees": actual,
            "recorded_fees": 0.0,
            "modelled_taker_fee": modelled_fee,
            "unrated_taker_notional": unrated_taker,
            "taker_buy_share": taker_buy / buy if buy else None,
            "ft_buy": ft_buy,
            "ft_sell": ft_sell,
            "ft_settlement": ft_settle,
            "ft_pnl_before_fees": ft_pnl,
            "half_pnl_before_fees": half_pnl,
            "off_grid_pnl_before_fees": off_pnl,
            "grid_at_check_score": grid_at,
            "grid_minus_ft_pnl": None if grid_at is None else grid_at - ft_pnl,
            "excess_sold_shares": excess_shares,
            "excess_sale_proceeds": excess_proceeds,
            "both_outcome_conditions": both,
            "check_score": None if info["check_score"] is None else f"{info['check_score'][0]}-{info['check_score'][1]}",
            **{f"grid_{k}": v for k, v in stats.items()},
            **{f"buy_{fam}": by_family[fam]["buy"] for fam in sorted(set(FULL_TIME) | set(HALF) | set(OFF_GRID) | set(by_family))},
        },
        "ablations": ablations,
        "profit": profit,
        "paths": snapshots(records, held, wins, markets, info),
        "events": capital_events(records, markets, info),
        "by_family": by_family,
    }


def accounts_frame() -> pd.DataFrame:
    prior = json.loads(PRIOR_TWENTY.read_text())
    rows = []
    for slot, value in prior["accounts"].items():
        if value.get("status") != "selected":
            continue
        rows.append({
            "slot": slot,
            "account": value["account"],
            "proxy_wallet": value["proxy_wallet"],
            "group": value["group"],
            "selection_rule": value["rule"],
            "paper_peak_outstanding": value["peak_outstanding"],
            "paper_season_profit": value["season"],
        })
    frame = pd.DataFrame(rows)
    if set(frame.account) != set(ACCOUNTS):
        raise SystemExit("account list does not match the frozen six")
    return frame


def main() -> None:
    ensure()
    mode = sys.argv[1] if len(sys.argv) > 1 else "checkpoint"
    accounts = accounts_frame()
    prior = json.loads(PRIOR_TWENTY.read_text())
    original = set(prior["fixtures"])
    catalog = load_catalog()
    fees = load_fees(catalog)
    write_json(OUT / "configuration.json", {
        "accounts": accounts.drop(columns=["proxy_wallet"]).to_dict(orient="records"),
        "n_fixtures_in_archive": len(catalog),
        "original_twenty": sorted(original),
        "selection": "The same six purposively selected case-study accounts. Not re-ranked.",
        "representative_rule": "For maps, the traded fixture whose purchase notional is closest to that account's median. Earlier kickoff breaks a tie.",
        "profit": "Primary result is before fees. Modelled taker fee uses the stored per-condition fee_rate and fee_exponent on taker fills only.",
        "capital_clock": "Primary release is max(kickoff+4h, last fill+60m), the football paper's clock. Sensitivity releases remaining cost at the platform finished stamp.",
    })
    fills = extract(accounts, catalog)
    print("catalog", len(catalog), "fills", len(fills), "fees", len(fees), flush=True)
    if mode == "checkpoint":
        targets = []
        groups = sorted(f for f, info in catalog.items() if info["stage"] == "group")
        p001 = fills.loc[fills.account.eq("P001")]
        for fixture in groups:
            if (p001.fixture == fixture).any():
                targets.append(fixture)
                break
        targets.append("fifwc-esp-arg-2026-07-19")
        run(fills, catalog, fees, accounts, original, targets, {"P001"}, checkpoint=True)
        return
    run(fills, catalog, fees, accounts, original, list(catalog), set(ACCOUNTS), checkpoint=False)


def run(fills, catalog, fees, accounts, original, fixtures, who, checkpoint: bool) -> None:
    t0 = time.time()
    summaries = []
    ablations = []
    payoff_frames = []
    paths = []
    family_rows = []
    events = []
    for i, fixture in enumerate(fixtures):
        info = catalog[fixture]
        markets = {m["condition_id"]: m for m in info["markets"]}
        wins = vectors_for(info)
        part = fills.loc[fills.fixture.eq(fixture)]
        for account in who:
            book = part.loc[part.account.eq(account)]
            if book.empty:
                continue
            done = process(account, fixture, book, info, wins, fees, markets)
            done["summary"]["in_original_twenty"] = fixture in original
            done["summary"]["archived_full_time_families"] = len(set(info["families_available"]) & FULL_TIME)
            done["summary"]["extra_time_listed_but_no_fills"] = "soccer_extra_time" in info["families_available"]
            summaries.append(done["summary"])
            ablations.extend(done["ablations"])
            for row in done["paths"]:
                row["account"] = account
                row["fixture"] = fixture
                paths.append(row)
            for family, values in done["by_family"].items():
                family_rows.append({"account": account, "fixture": fixture, "stage": info["stage"], "family": family, **values,
                                    "pnl_before_fees": values["sell"] + values["settle"] - values["buy"]})
            idx = np.arange(GRID * GRID)
            payoff_frames.append(pd.DataFrame({
                "account": account,
                "fixture": fixture,
                "home_goals": idx // GRID,
                "away_goals": idx % GRID,
                "full_time_profit": done["profit"],
                "full_time_cost": done["summary"]["grid_net_cost"],
            }))
            for ts, delta, family, kind in done["events"]:
                if kind == "release_finished":
                    events.append((account, ts, delta, family, "finished", info["knockout"]))
                elif kind == "release_paper":
                    events.append((account, ts, delta, family, "paper", info["knockout"]))
                else:
                    events.append((account, ts, delta, family, "paper", info["knockout"]))
                    events.append((account, ts, delta, family, "finished", info["knockout"]))
        if checkpoint or i % 10 == 0:
            print(f"{i+1}/{len(fixtures)} {fixture} {time.time()-t0:.0f}s", flush=True)
    summary = pd.DataFrame(summaries)
    if checkpoint:
        print(summary[["fixture", "fills", "buy_cost", "sell_proceeds", "actual_pnl_before_fees",
                       "ft_pnl_before_fees", "grid_at_check_score", "grid_minus_ft_pnl",
                       "excess_sold_shares", "modelled_taker_fee", "grid_worst", "grid_positive_share_unweighted"]].to_string(index=False))
        write_json(DATA / "checkpoint.json", {"fixtures": summary.fixture.tolist(), "max_abs_gap": float(summary.grid_minus_ft_pnl.abs().max())})
        print("checkpoint only", flush=True)
        return
    summary.to_parquet(OUT / "account_fixture_results.parquet", index=False)
    summary.to_parquet(TABLES / "account_fixture_results.parquet", index=False)
    pd.concat(payoff_frames, ignore_index=True).to_parquet(OUT / "score_state_payoffs.parquet", index=False)
    pd.DataFrame(paths).to_parquet(OUT / "inventory_paths.parquet", index=False)
    pd.DataFrame(ablations).to_csv(OUT / "family_ablation.csv", index=False)
    pd.DataFrame(family_rows).to_csv(TABLES / "family_cash.csv", index=False)
    ev = pd.DataFrame(events, columns=["account", "timestamp", "delta", "family", "clock", "knockout"])
    ev.to_parquet(DATA / "capital_events.parquet", index=False)
    print("rows", len(summary), "gap", float(summary.grid_minus_ft_pnl.abs().max()),
          "excess", float(summary.excess_sold_shares.sum()), f"{time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
