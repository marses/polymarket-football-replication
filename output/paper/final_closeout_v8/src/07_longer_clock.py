"""Six- and eight-hour settlement allowances for the 191 accounts.

The primary clock is four hours. These two are longer. They are written here
and do not replace the saved capital table.
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

def _repo_root() -> Path:
    here = Path(__file__).resolve()
    for candidate in [here, *here.parents]:
        if (candidate / "REPLICATION_ROOT").exists():
            return candidate
    raise RuntimeError("REPLICATION_ROOT marker not found")


import numpy as np
import pandas as pd

ROOT = _repo_root()
OUT = ROOT / "output/paper/final_closeout_v8/data"
MINUTE = ROOT / "output/paper/final_empirical_closeout/data/minute_fills.parquet"
FLAGS = ROOT / "output/paper/final_empirical_closeout/data/wallet_flags.parquet"
CAP = ROOT / "output/paper/final_empirical_closeout/src/02_capital.py"


def main() -> None:
    sys.modules.pop("common", None)
    sys.path.insert(0, str(CAP.parent))
    spec = importlib.util.spec_from_file_location("closeout_capital", CAP)
    cap = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cap)
    flags = pd.read_parquet(FLAGS, columns=["proxy_wallet", "is_191", "is_p001", "is_l001"])
    keep = set(flags.loc[flags.is_191.eq(True), "proxy_wallet"])
    raw = pd.read_parquet(MINUTE)
    raw = raw[raw.proxy_wallet.isin(keep)]
    print(f"rows {len(raw):,}", flush=True)
    base = {}
    tail = {}
    n = 0
    for (wallet, token), g in raw.groupby(["proxy_wallet", "token_id"], sort=False):
        g = g.sort_values("minute_ts")
        et, ed, remain, last, kick, resolved, *_ = cap.lots_and_sales(g, average=False)
        n += 1
        if last is None:
            continue
        b = base.setdefault(wallet, [[], []])
        b[0].extend(et)
        b[1].extend(ed)
        tail.setdefault(wallet, []).append((float(remain), int(last), float(kick)))
        if n % 20000 == 0:
            print(f"tokens {n:,}", flush=True)
    print(f"tokens {n:,}", flush=True)

    def events(hours: int):
        cached = {}
        for wallet, (ts, ds) in base.items():
            extra_t, extra_d = [], []
            for remain, last, kick in tail[wallet]:
                grace = last + 3600
                clock = (kick + hours * 3600) if np.isfinite(kick) else grace
                extra_t.append(int(max(clock, grace)))
                extra_d.append(-remain)
            cached[wallet] = (np.asarray(ts + extra_t, np.int64), np.asarray(ds + extra_d, float))
        return cached

    groups = {
        "all_191": set(flags.loc[flags.is_191.eq(True), "proxy_wallet"]),
        "P001": set(flags.loc[flags.is_p001.eq(True), "proxy_wallet"]),
        "L001": set(flags.loc[flags.is_l001.eq(True), "proxy_wallet"]),
    }
    out = {}
    for hours in (6, 8):
        cached = events(hours)
        individual = {w: cap.integrate(ts, ds) for w, (ts, ds) in cached.items()}
        out[f"h{hours}_g60"] = {}
        for name, members in groups.items():
            members = [w for w in members if w in individual]
            ts = np.concatenate([cached[w][0] for w in members])
            ds = np.concatenate([cached[w][1] for w in members])
            peak = cap.integrate(ts, ds)["peak"]
            out[f"h{hours}_g60"][name] = {
                "n": len(members),
                "avg_sum": float(sum(individual[w]["avg"] for w in members)),
                "simultaneous_peak": float(peak),
                "max_wallet_peak": float(max(individual[w]["peak"] for w in members)),
            }
            print(hours, name, out[f"h{hours}_g60"][name], flush=True)
    (OUT / "capital_longer_clocks.json").write_text(json.dumps(out, indent=2))
    print("clocks done")


if __name__ == "__main__":
    main()
