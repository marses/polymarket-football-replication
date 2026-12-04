"""Settlement-clock sensitivities on the close-out minute tape.

The intra-trade inventory is FIFO, the same reconstruction as the close-out.
Only the release time changes. A kickoff clock never releases a position before
the last fill plus the grace period:

    t_release = max(kickoff + h, last_fill + grace)

A second family releases at last_fill + grace and ignores kickoff. That family
is a sensitivity. It is not the primary convention, because a position whose
last fill was before the match would be treated as settled before the match
ended, and the club conditions have no resolution timestamp.

The primary convention remains kickoff plus four hours, with a 60-minute grace.
The 312 World Cup moneylines that do have a resolution time settle about four
to five hours after kickoff. Club markets do not have that timestamp.
"""
from __future__ import annotations

import importlib.util
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

def _repo_root() -> Path:
    here = Path(__file__).resolve()
    for candidate in [here, *here.parents]:
        if (candidate / "REPLICATION_ROOT").exists():
            return candidate
    raise RuntimeError("REPLICATION_ROOT marker not found")


import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common import DATA, DIAG, FLAGS, MINUTE, TABLES  # noqa: E402

CAP_PATH = _repo_root() / "output/paper/final_empirical_closeout/src/02_capital.py"


def epoch(iso: str) -> int:
    return int(datetime.fromisoformat(iso).replace(tzinfo=timezone.utc).timestamp())


def load_cap():
    # The close-out module imports `common`. This script already loaded its own
    # common, so that name has to be out of the module cache before the import.
    sys.modules.pop("common", None)
    sys.path.insert(0, str(CAP_PATH.parent))
    spec = importlib.util.spec_from_file_location("closeout_capital", CAP_PATH)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def release(last, kick, hours, grace_min):
    last = int(last)
    grace = grace_min * 60
    if hours is None:
        return last + grace
    clock = (kick + int(hours * 3600)) if np.isfinite(kick) else (last + grace)
    return int(max(clock, last + grace))


def integrate_window(times, deltas, t0, t1):
    if len(times) == 0 or t1 <= t0:
        return {"avg": 0.0, "peak": 0.0}
    order = np.argsort(times, kind="mergesort")
    times = np.asarray(times, np.int64)[order]
    deltas = np.asarray(deltas, float)[order]
    change = np.flatnonzero(np.diff(times)) + 1
    starts = np.r_[0, change]
    t = times[starts]
    d = np.add.reduceat(deltas, starts)
    c = 0.0
    i = 0
    while i < len(t) and t[i] < t0:
        c += d[i]
        i += 1
    c = max(c, 0.0)
    area = 0.0
    peak = c
    prev = t0
    j = i
    while j < len(t) and t[j] <= t1:
        area += c * (t[j] - prev)
        c = max(0.0, c + d[j])
        peak = max(peak, c)
        prev = t[j]
        j += 1
    area += c * (t1 - prev)
    return {"avg": float(area / (t1 - t0)), "peak": float(peak)}


def main() -> None:
    DATA.mkdir(parents=True, exist_ok=True)
    TABLES.mkdir(parents=True, exist_ok=True)
    cap = load_cap()
    raw = pd.read_parquet(MINUTE)
    print(f"minute rows {len(raw):,}", flush=True)
    flags = pd.read_parquet(FLAGS)
    # (name, hours or None, grace minutes). Hours None means last-fill only.
    modes = [
        ("h2_g60", 2, 60),
        ("h2_5_g60", 2.5, 60),
        ("h3_g60", 3, 60),
        ("h4_g60", 4, 60),
        ("last_5", None, 5),
        ("last_15", None, 15),
        ("last_30", None, 30),
        ("last_60", None, 60),
        ("last_120", None, 120),
    ]
    base = {}
    tail = {}
    late = []
    n = 0
    for (wallet, token), g in raw.groupby(["proxy_wallet", "token_id"], sort=False):
        g = g.sort_values("minute_ts")
        et, ed, remain, last, kick, resolved, excess_sh, excess_pr, after2, after4, buy_total = cap.lots_and_sales(g, average=False)
        n += 1
        if last is None:
            continue
        b = base.setdefault(wallet, [[], []])
        b[0].extend(et)
        b[1].extend(ed)
        tail.setdefault(wallet, []).append((float(remain), int(last), float(kick), float(resolved)))
        if after2 > 0 or after4 > 0:
            late.append((wallet, after2, after4, buy_total))
        if n % 40000 == 0:
            print(f"tokens {n:,}", flush=True)
    print(f"tokens {n:,} wallets {len(base):,}", flush=True)

    def events_for(wallet, hours, grace):
        ts, ds = base[wallet]
        extra_t, extra_d = [], []
        for remain, last, kick, resolved in tail[wallet]:
            extra_t.append(release(last, kick, hours, grace))
            extra_d.append(-remain)
        return np.asarray(ts + extra_t, np.int64), np.asarray(ds + extra_d, float)

    groups = {
        "P001": set(flags.loc[flags.is_p001, "proxy_wallet"]),
        "L001": set(flags.loc[flags.is_l001, "proxy_wallet"]),
        "P002": set(flags.loc[flags.is_p002, "proxy_wallet"]),
        "other_27": set(flags.loc[flags.is_p5 & ~flags.is_p001, "proxy_wallet"]),
        "remaining_26": set(flags.loc[flags.is_p5 & ~flags.is_p001 & ~flags.is_p002, "proxy_wallet"]),
        "other_189": set(flags.loc[flags.is_191 & ~flags.is_p001 & ~flags.is_l001, "proxy_wallet"]),
        "strict_28": set(flags.loc[flags.is_p5, "proxy_wallet"]),
        "group_91": set(flags.loc[flags.is_91, "proxy_wallet"]),
        "persistent_18": set(flags.loc[flags.is_18, "proxy_wallet"]),
        "symmetric_31": set(flags.loc[flags.is_31, "proxy_wallet"]),
        "reversing_38": set(flags.loc[flags.is_38, "proxy_wallet"]),
        "other_29": set(flags.loc[flags.is_29, "proxy_wallet"]),
        "outside_105": set(flags.loc[flags.group191 == "other_outside_105", "proxy_wallet"]),
        "all_191": set(flags.loc[flags.is_191, "proxy_wallet"]),
    }
    # Wallets in the minute tape.
    have = set(base)
    rows = []
    period_bounds = {
        "season": (epoch("2026-01-01"), epoch("2026-11-01")),
        "early": (epoch("2026-01-01"), epoch("2026-06-01")),
        "middle": (epoch("2026-06-01"), epoch("2026-08-01")),
        "late": (epoch("2026-08-01"), epoch("2026-11-01")),
    }
    # Primary full-season stats for every mode, plus the three periods for the primary clock.
    primary = "h4_g60"
    for name, hours, grace in modes:
        print(f"integrating {name}", flush=True)
        cached = {w: events_for(w, hours, grace) for w in have}
        individual = {}
        for wallet, (ts, ds) in cached.items():
            stats = cap.integrate(ts, ds)
            hourly = stats.pop("hourly")
            individual[wallet] = {**stats, "hourly": hourly if name == primary else None}
        for gname, members in groups.items():
            members = [w for w in members if w in individual]
            if not members:
                continue
            avg = sum(individual[w]["avg"] for w in members)
            peak_sum = sum(individual[w]["peak"] for w in members)
            # Simultaneous path: sum the hour samples. The event-time peak can be higher.
            if name == primary:
                hours_mat = np.vstack([individual[w]["hourly"] for w in members])
                sim_peak_hour = float(hours_mat.sum(0).max())
            else:
                sim_peak_hour = None
            # Event-time simultaneous peak from concatenated events, for the primary and the two extremes.
            event_peak = None
            if name in (primary, "h2_g60", "last_60"):
                ts = np.concatenate([cached[w][0] for w in members])
                ds = np.concatenate([cached[w][1] for w in members])
                event_peak = cap.integrate(ts, ds)["peak"]
            rows.append({
                "mode": name, "group": gname, "n": len(members),
                "avg_sum": avg, "sum_of_peaks": peak_sum,
                "simultaneous_peak_event": event_peak,
                "simultaneous_peak_hour_sample": sim_peak_hour,
                "median_wallet_avg": float(np.median([individual[w]["avg"] for w in members])),
                "max_wallet_peak": float(max(individual[w]["peak"] for w in members)),
            })
            if name == primary:
                for period, (a, b) in period_bounds.items():
                    if period == "season":
                        continue
                    ts = np.concatenate([cached[w][0] for w in members])
                    ds = np.concatenate([cached[w][1] for w in members])
                    st = integrate_window(ts, ds, a, b)
                    rows.append({
                        "mode": name, "group": gname, "n": len(members), "period": period,
                        "avg_sum": st["avg"], "simultaneous_peak_event": st["peak"],
                    })
        # Hours above thresholds for the two named accounts.
        if name == primary:
            above = {}
            for label, col in (("P001", "is_p001"), ("L001", "is_l001"), ("P002", "is_p002")):
                w = flags.loc[flags[col], "proxy_wallet"].iloc[0]
                h = individual[w]["hourly"]
                above[label] = {
                    "avg": individual[w]["avg"], "peak": individual[w]["peak"],
                    "hours_above_10k": int((h > 10_000).sum()),
                    "hours_above_100k": int((h > 100_000).sum()),
                    "hours_above_1m": int((h > 1_000_000).sum()),
                    "hour_sample_max": float(h.max()),
                }
            (DATA / "capital_hours_above.json").write_text(json.dumps(above, indent=2))
    pd.DataFrame(rows).to_csv(TABLES / "table_capital_clocks.csv", index=False)
    late = pd.DataFrame(late, columns=["proxy_wallet", "after_2h", "after_4h", "buy"])
    late = late.merge(flags[["proxy_wallet", "is_p001", "is_l001", "is_p5", "is_191"]], on="proxy_wallet", how="left")
    late_out = {}
    for label, mask in (
        ("P001", late.is_p001.fillna(False)),
        ("L001", late.is_l001.fillna(False)),
        ("all_191", late.is_191.fillna(False)),
    ):
        s = late.loc[mask]
        late_out[label] = {"after_2h": float(s.after_2h.sum()), "after_4h": float(s.after_4h.sum()), "buy_on_those_tokens": float(s.buy.sum())}
    (DATA / "late_buying_clocks.json").write_text(json.dumps(late_out, indent=2))
    print("clocks done", flush=True)


if __name__ == "__main__":
    main()
