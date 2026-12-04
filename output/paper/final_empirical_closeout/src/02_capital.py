"""Outstanding acquisition cost from the minute tape.

A sale reduces outstanding cost by the acquisition cost of the shares sold.
Sale proceeds are not subtracted from that cost.

A position is not released at the moment of a late fill. The release time is
the later of the assumed settlement and the last fill plus a holding interval.
The previous close-out used the later of settlement and the last fill, which
releases a late fill immediately. That rule is recomputed here as a comparison,
not as the baseline.

Club conditions have no resolution timestamp. The baseline assumption is
therefore kickoff plus four hours, chosen because the 312 World Cup moneyline
markets with a recorded resolution time resolve about four to five hours after
kickoff. The holding interval after a late fill is reported across five, fifteen,
thirty, sixty and one hundred and twenty minutes. World Cup moneyline resolution
timestamps are a separate sensitivity, not a silent replacement of the baseline.
"""
from __future__ import annotations

import json
import sys
from collections import deque
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import BROAD, COND, DATA, DIAG, FX, SM, TABLES, WCM, WC_FILLS  # noqa: E402

T0 = 1767225600  # 2026-01-01
T1 = 1793491200  # 2026-11-01
SPAN = T1 - T0
HOUR = 3600
GRACES = (5, 15, 30, 60, 120)


def log(msg: str) -> None:
    print(msg, flush=True)


def extract(con) -> pd.DataFrame:
    path = DATA / "minute_fills.parquet"
    if path.exists():
        log("minute extract exists")
        return pd.read_parquet(path)
    con.execute(f"""
        create table targets as select proxy_wallet from '{DATA / "capital_wallets.parquet"}'
    """)
    con.execute(f"""
        create table wc_res as
        select condition_id,
               epoch(try_cast(resolved_at as timestamptz)) resolved_at
        from '{WCM}'
        where resolved_at is not null
    """)
    con.execute(f"""
        create table fills as
        select f.proxy_wallet, f.condition_id, f.token_id,
               cast(f.timestamp // 60 * 60 as bigint) minute_ts,
               sum(case when f.side = 'BUY' then f.price * f.size else 0 end) buy_cost,
               sum(case when f.side = 'BUY' then f.size else 0 end) buy_sh,
               sum(case when f.side = 'SELL' then f.size else 0 end) sell_sh,
               sum(case when f.side = 'SELL' then f.price * f.size else 0 end) sell_proceeds
        from (
            select timestamp, proxy_wallet, condition_id, token_id, side, price, size
            from read_parquet('{BROAD}', union_by_name=true)
            union all
            select timestamp, proxy_wallet, condition_id, token_id, side, price, size
            from read_parquet('{WC_FILLS}', union_by_name=true)
        ) f
        join targets t on t.proxy_wallet = f.proxy_wallet
        group by 1, 2, 3, 4
    """)
    con.execute(f"""
        copy (
          select f.*, c.kickoff, r.resolved_at
          from fills f
          left join '{COND}' c on c.condition_id = f.condition_id
          left join wc_res r on r.condition_id = f.condition_id
        ) to '{path}' (format parquet, compression zstd)
    """)
    log("minute extract written")
    return pd.read_parquet(path)


def lots_and_sales(g: pd.DataFrame, average: bool):
    """Return intra-life cost events, remaining cost, last fill, kickoff, resolved."""
    events_t = []
    events_d = []
    excess_sh = 0.0
    excess_proceeds = 0.0
    bought_after_2h = 0.0
    bought_after_4h = 0.0
    buy_total = 0.0
    last = None
    kick = g.kickoff.iloc[0]
    resolved = g.resolved_at.iloc[0]
    kick = float(kick) if pd.notna(kick) else np.nan
    resolved = float(resolved) if pd.notna(resolved) else np.nan
    if average:
        sh = 0.0
        cost = 0.0
        for row in g.itertuples(index=False):
            t = int(row.minute_ts)
            last = t
            if row.buy_sh > 0:
                sh += row.buy_sh
                cost += row.buy_cost
                events_t.append(t)
                events_d.append(row.buy_cost)
                buy_total += row.buy_cost
                if np.isfinite(kick):
                    if t > kick + 2 * HOUR:
                        bought_after_2h += row.buy_cost
                    if t > kick + 4 * HOUR:
                        bought_after_4h += row.buy_cost
            if row.sell_sh > 0:
                take = row.sell_sh
                if sh > 1e-9:
                    used = min(take, sh)
                    rel = cost * (used / sh)
                    sh -= used
                    cost -= rel
                    take -= used
                    events_t.append(t)
                    events_d.append(-rel)
                if take > 1e-6:
                    excess_sh += take
                    excess_proceeds += row.sell_proceeds * (take / row.sell_sh)
        remain = cost
    else:
        lots = deque()
        for row in g.itertuples(index=False):
            t = int(row.minute_ts)
            last = t
            if row.buy_sh > 0:
                lots.append([row.buy_sh, row.buy_cost])
                events_t.append(t)
                events_d.append(row.buy_cost)
                buy_total += row.buy_cost
                if np.isfinite(kick):
                    if t > kick + 2 * HOUR:
                        bought_after_2h += row.buy_cost
                    if t > kick + 4 * HOUR:
                        bought_after_4h += row.buy_cost
            if row.sell_sh > 0:
                need = row.sell_sh
                released = 0.0
                while need > 1e-9 and lots:
                    lot_sh, lot_cost = lots[0]
                    take = min(need, lot_sh)
                    rel = lot_cost * (take / lot_sh)
                    lot_sh -= take
                    lot_cost -= rel
                    need -= take
                    released += rel
                    if lot_sh <= 1e-8:
                        lots.popleft()
                    else:
                        lots[0][0] = lot_sh
                        lots[0][1] = lot_cost
                if need > 1e-6:
                    excess_sh += need
                    excess_proceeds += row.sell_proceeds * (need / row.sell_sh)
                events_t.append(t)
                events_d.append(-released)
        remain = sum(c for _, c in lots)
    return events_t, events_d, remain, last, kick, resolved, excess_sh, excess_proceeds, bought_after_2h, bought_after_4h, buy_total


def release_time(last, kick, resolved, mode: str) -> int:
    last = int(last)
    if mode == "previous_immediate":
        # The rule the previous close-out used. A fill after the clock is released at the fill.
        clock = (kick + 2 * HOUR) if np.isfinite(kick) else last
        return int(max(clock, last) + 2)
    if mode == "wc_resolved_else_60":
        if np.isfinite(resolved) and resolved >= last:
            return int(resolved)
        return last + 60 * 60
    if mode.startswith("grace_"):
        grace = int(mode.split("_")[1]) * 60
        clock = (kick + 4 * HOUR) if np.isfinite(kick) else (last + grace)
        return int(max(clock, last + grace))
    raise ValueError(mode)


def integrate(times: np.ndarray, deltas: np.ndarray):
    if len(times) == 0:
        return {"avg": 0.0, "peak": 0.0, "hours_open": 0.0, "p50": 0.0, "p90": 0.0}
    order = np.argsort(times, kind="mergesort")
    times = times[order]
    deltas = deltas[order]
    # collapse duplicate timestamps
    change = np.flatnonzero(np.diff(times)) + 1
    starts = np.r_[0, change]
    t = times[starts]
    d = np.add.reduceat(deltas, starts)
    c = 0.0
    i = 0
    while i < len(t) and t[i] < T0:
        c += d[i]
        i += 1
    c = max(c, 0.0)
    area = 0.0
    open_s = 0.0
    peak = c
    samples = []
    prev = T0
    next_hour = T0
    j = i
    while next_hour < T1:
        while j < len(t) and t[j] <= next_hour:
            area += c * (t[j] - prev)
            if c > 1:
                open_s += t[j] - prev
            c = max(0.0, c + d[j])
            peak = max(peak, c)
            prev = t[j]
            j += 1
        area += c * (next_hour - prev)
        if c > 1:
            open_s += next_hour - prev
        samples.append(c)
        prev = next_hour
        next_hour += HOUR
    samples = np.asarray(samples)
    return {
        "avg": float(area / SPAN),
        "peak": float(peak),
        "hours_open": float(open_s / HOUR),
        "p50": float(np.median(samples)),
        "p90": float(np.quantile(samples, 0.9)),
        "hourly": samples,
    }


def main() -> None:
    for p in (DATA, TABLES, DIAG):
        p.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    con.execute("set memory_limit='8GB'")
    con.execute("set threads=4")
    con.execute(f"set temp_directory='{DIAG / 'tmp'}'")
    (DIAG / "tmp").mkdir(parents=True, exist_ok=True)
    raw = extract(con)
    log(f"minute rows {len(raw):,}")
    flags = pd.read_parquet(DATA / "wallet_flags.parquet")
    buy_check = con.execute(f"""
        select sum(b.buy_cost) extracted,
               (select sum(buy_notional) from '{SM}' s
                join '{DATA / "capital_wallets.parquet"}' w on w.proxy_wallet = s.proxy_wallet) summary
        from '{DATA / "minute_fills.parquet"}' b
    """).fetchone()
    log(f"buy extracted {buy_check[0]:,.0f} summary {buy_check[1]:,.0f}")
    (DIAG / "capital_buy_check.json").write_text(json.dumps({
        "extracted": float(buy_check[0]), "summary": float(buy_check[1]),
        "ratio": float(buy_check[0] / buy_check[1]),
    }, indent=2))

    modes = [f"grace_{g}" for g in GRACES] + ["previous_immediate", "wc_resolved_else_60"]
    # Per wallet, per mode, the event arrays. Built from token results.
    wallet_events = {m: {} for m in modes}
    excess_rows = []
    late_rows = []
    n_tokens = 0
    for (wallet, token), g in raw.groupby(["proxy_wallet", "token_id"], sort=False):
        g = g.sort_values("minute_ts")
        n_tokens += 1
        et, ed, remain, last, kick, resolved, excess_sh, excess_pr, after2, after4, buy_total = lots_and_sales(g, average=False)
        if excess_sh > 1e-4:
            excess_rows.append((wallet, token, excess_sh, excess_pr))
        if after2 > 0 or after4 > 0:
            late_rows.append((wallet, after2, after4, buy_total))
        et_a, ed_a, remain_a, *_ = lots_and_sales(g, average=True) if False else (None, None, None)
        for mode in modes:
            if last is None:
                continue
            rt = release_time(last, kick, resolved, mode)
            times = et + [rt]
            deltas = ed + [-remain]
            bucket = wallet_events[mode].setdefault(wallet, [[], []])
            bucket[0].extend(times)
            bucket[1].extend(deltas)
        if n_tokens % 20000 == 0:
            log(f"tokens {n_tokens:,}")
    log(f"tokens {n_tokens:,}")

    # Average-cost sensitivity on the baseline grace_60 only, for the same wallets.
    ac_events = {}
    for (wallet, token), g in raw.groupby(["proxy_wallet", "token_id"], sort=False):
        g = g.sort_values("minute_ts")
        et, ed, remain, last, kick, resolved, *_ = lots_and_sales(g, average=True)
        if last is None:
            continue
        rt = release_time(last, kick, resolved, "grace_60")
        bucket = ac_events.setdefault(wallet, [[], []])
        bucket[0].extend(et + [rt])
        bucket[1].extend(ed + [-remain])

    def summarise(event_map, mode):
        rows = []
        hourly = {}
        for wallet, (ts, ds) in event_map.items():
            stats = integrate(np.asarray(ts, np.int64), np.asarray(ds, float))
            hourly[wallet] = stats.pop("hourly")
            rows.append({"proxy_wallet": wallet, "mode": mode, **stats})
        return pd.DataFrame(rows), hourly

    base_rows = []
    hourly_store = {}
    for mode, event_map in wallet_events.items():
        frame, hourly = summarise(event_map, mode)
        base_rows.append(frame)
        if mode in ("grace_60", "previous_immediate", "grace_120"):
            hourly_store[mode] = hourly
        log(f"integrated {mode}")
    ac_frame, _ = summarise(ac_events, "average_cost_grace_60")
    base_rows.append(ac_frame)
    wallets = pd.concat(base_rows, ignore_index=True)
    wallets = wallets.merge(flags, on="proxy_wallet", how="left")
    wallets.to_parquet(DATA / "capital_wallets_event.parquet", index=False)

    # Group sums of averages, and the simultaneous path, for grace_60 and the comparison modes.
    group_defs = {
        "all_191": flags.is_191,
        "p001": flags.is_p001,
        "l001": flags.is_l001,
        "other_189": flags.is_191 & ~flags.is_p001 & ~flags.is_l001,
        "p5": flags.is_p5,
        "other_27": flags.is_p5 & ~flags.is_p001,
        "group_91": flags.is_91,
        "persistent_18": flags.is_18,
        "reversing_38": flags.is_38,
        "other_large_29": flags.is_29,
        "outside_105": flags.group191 == "other_outside_105",
        "symmetric_31": flags.is_31,
    }
    id_of = {row.proxy_wallet: i for i, row in flags.iterrows()}
    group_rows = []
    path_frames = []
    for mode in ("grace_60", "grace_5", "grace_15", "grace_30", "grace_120", "previous_immediate", "wc_resolved_else_60", "average_cost_grace_60"):
        sub = wallets[wallets["mode"] == mode]
        by = sub.set_index("proxy_wallet")
        events = wallet_events[mode] if mode != "average_cost_grace_60" else ac_events
        for name, mask in group_defs.items():
            members = flags.loc[mask, "proxy_wallet"]
            have = [w for w in members if w in by.index]
            if not have:
                continue
            avg_sum = float(by.loc[have, "avg"].sum())
            # simultaneous path
            ts, ds = [], []
            for w in have:
                if w not in events:
                    continue
                ts.extend(events[w][0])
                ds.extend(events[w][1])
            stats = integrate(np.asarray(ts, np.int64), np.asarray(ds, float))
            path = stats.pop("hourly")
            group_rows.append({
                "group": name, "mode": mode, "wallets": len(have),
                "sum_of_averages": avg_sum,
                "simultaneous_average": stats["avg"],
                "simultaneous_peak": stats["peak"],
                "median_wallet_average": float(by.loc[have, "avg"].median()),
                "median_wallet_peak": float(by.loc[have, "peak"].median()),
                "max_wallet_peak": float(by.loc[have, "peak"].max()),
                "p90_wallet_peak": float(by.loc[have, "peak"].quantile(0.9)),
            })
            if mode == "grace_60" and name in ("p001", "l001", "other_27", "all_191", "other_189"):
                path_frames.append(pd.DataFrame({"hour": np.arange(len(path)), "group": name, "outstanding": path}))
        log(f"groups {mode}")
    pd.DataFrame(group_rows).to_csv(TABLES / "table_09_capital_groups.csv", index=False)
    if path_frames:
        pd.concat(path_frames, ignore_index=True).to_csv(TABLES / "capital_hourly_paths.csv", index=False)

    # Excess shares and late purchases.
    excess = pd.DataFrame(excess_rows, columns=["proxy_wallet", "token_id", "excess_shares", "excess_proceeds"])
    excess = excess.merge(flags[["proxy_wallet", "is_p001", "is_l001", "is_p5", "is_191"]], on="proxy_wallet", how="left")
    excess_summary = {
        "tokens": int(len(excess)),
        "wallets": int(excess.proxy_wallet.nunique()) if len(excess) else 0,
        "shares": float(excess.excess_shares.sum()) if len(excess) else 0.0,
        "proceeds_on_unmatched_shares": float(excess.excess_proceeds.sum()) if len(excess) else 0.0,
        "shares_p001": float(excess.loc[excess.is_p001, "excess_shares"].sum()) if len(excess) else 0.0,
        "shares_l001": float(excess.loc[excess.is_l001, "excess_shares"].sum()) if len(excess) else 0.0,
        "shares_p5": float(excess.loc[excess.is_p5, "excess_shares"].sum()) if len(excess) else 0.0,
        "shares_191": float(excess.loc[excess.is_191, "excess_shares"].sum()) if len(excess) else 0.0,
    }
    if len(excess):
        top = excess.groupby("proxy_wallet").excess_shares.sum().sort_values(ascending=False).head(10)
        excess_summary["top10_share_of_excess"] = float(top.sum() / excess.excess_shares.sum())
    (DIAG / "excess_shares.json").write_text(json.dumps(excess_summary, indent=2))
    log(json.dumps(excess_summary))

    late = pd.DataFrame(late_rows, columns=["proxy_wallet", "after_2h", "after_4h", "buy"])
    late = late.groupby("proxy_wallet", as_index=False).sum()
    late = late.merge(flags[["proxy_wallet", "is_p001", "is_p5", "is_191"]], on="proxy_wallet", how="left")
    def late_sum(mask):
        s = late.loc[mask]
        return {"buy": float(s.buy.sum()), "after_kickoff_plus_2h": float(s.after_2h.sum()), "after_kickoff_plus_4h": float(s.after_4h.sum())}
    late_out = {
        "all_extracted": late_sum(np.ones(len(late), dtype=bool)),
        "p001": late_sum(late.is_p001.fillna(False)),
        "p5": late_sum(late.is_p5.fillna(False)),
        "wallets_191": late_sum(late.is_191.fillna(False)),
    }
    (DIAG / "late_purchases.json").write_text(json.dumps(late_out, indent=2))
    log("capital done")


if __name__ == "__main__":
    main()
