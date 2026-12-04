"""Loss-concentration correction, and the named accounts inside the rolling screens.

The first concentration pass cumulated negative numbers with a search that
assumes an increasing series. This script uses absolute losses.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import DATA, FLAGS, FX, KW, TABLES  # noqa: E402

SLICES = [
    ("jan_mar_to_april", ["2026-01", "2026-02", "2026-03"], ["2026-04"]),
    ("jan_apr_to_may", ["2026-01", "2026-02", "2026-03", "2026-04"], ["2026-05"]),
    ("jan_may_to_world_cup", ["2026-01", "2026-02", "2026-03", "2026-04", "2026-05"], ["2026-06", "2026-07"]),
    ("jan_jul_to_august", ["2026-01", "2026-02", "2026-03", "2026-04", "2026-05", "2026-06", "2026-07"], ["2026-08"]),
    ("jan_aug_to_september", ["2026-01", "2026-02", "2026-03", "2026-04", "2026-05", "2026-06", "2026-07", "2026-08"], ["2026-09"]),
    ("jan_sep_to_october", ["2026-01", "2026-02", "2026-03", "2026-04", "2026-05", "2026-06", "2026-07", "2026-08", "2026-09"], ["2026-10"]),
]


def drop3(v):
    if v.size <= 3:
        return 0.0
    return float(v.sum() - np.partition(v, v.size - 3)[-3:].sum())


def n_for(sorted_desc, total, frac):
    if total <= 0 or len(sorted_desc) == 0:
        return None
    c = np.cumsum(sorted_desc)
    return int(np.searchsorted(c, frac * total, side="left") + 1)


def main() -> None:
    flags = pd.read_parquet(FLAGS)
    p001 = flags.loc[flags.is_p001, "proxy_wallet"].iloc[0]
    l001 = flags.loc[flags.is_l001, "proxy_wallet"].iloc[0]
    k = pd.read_parquet(KW, columns=["proxy_wallet", "season_pnl"])
    ids = set(flags.loc[flags.is_191, "proxy_wallet"])
    x = k.loc[k.proxy_wallet.isin(ids), "season_pnl"].fillna(0).to_numpy()
    losses = np.sort(np.abs(x[x < 0]))[::-1]
    gains = np.sort(x[x > 0])[::-1]
    out = {
        "wallets_for_50_of_gains": n_for(gains, gains.sum(), 0.5),
        "wallets_for_75_of_gains": n_for(gains, gains.sum(), 0.75),
        "wallets_for_90_of_gains": n_for(gains, gains.sum(), 0.9),
        "wallets_for_50_of_losses": n_for(losses, losses.sum(), 0.5),
        "wallets_for_75_of_losses": n_for(losses, losses.sum(), 0.75),
        "wallets_for_90_of_losses": n_for(losses, losses.sum(), 0.9),
        "loss_top1": float(losses[0]),
        "loss_top5": float(losses[:5].sum()),
        "loss_top10": float(losses[:10].sum()),
    }
    (DATA / "concentration_losses_fixed.json").write_text(json.dumps(out, indent=2))
    print("concentration", out, flush=True)

    con = duckdb.connect()
    con.execute("set memory_limit='4GB'")
    fx = con.execute(f"""
        select proxy_wallet, kickoff_month, resolved_pnl pnl, buy_notional buy
        from '{FX}'
        where resolved_pnl is not null
          and kickoff_month between '2026-01' and '2026-10'
    """).fetchdf()
    named = {p001: "P001", l001: "L001"}
    rows = []
    for min_fix in (40, 100):
        for name, sel_m, ev_m in SLICES:
            sel = fx[fx.kickoff_month.isin(sel_m)]
            chosen = []
            for w, g in sel.groupby("proxy_wallet"):
                v = g.pnl.to_numpy()
                if v.size >= min_fix and drop3(v) > 0:
                    chosen.append(w)
            chosen = set(chosen)
            ev = fx[fx.kickoff_month.isin(ev_m)]
            agg = ev.groupby("proxy_wallet").agg(pnl=("pnl", "sum"), buy=("buy", "sum"))
            traded = [w for w in chosen if w in agg.index and agg.at[w, "buy"] > 0]
            total = float(agg.loc[traded, "pnl"].sum()) if traded else 0.0
            rec = {"screen": name, "min_fixtures": min_fix, "n_traded": len(traded), "pnl": total}
            for addr, label in named.items():
                selected = addr in chosen
                traded_ok = addr in traded
                rec[f"{label}_selected"] = bool(selected)
                rec[f"{label}_traded"] = bool(traded_ok)
                rec[f"{label}_pnl"] = float(agg.at[addr, "pnl"]) if traded_ok else 0.0
                rec[f"{label}_buy"] = float(agg.at[addr, "buy"]) if traded_ok else 0.0
            rest = [w for w in traded if w not in named]
            rec["pnl_without_p001_l001"] = float(agg.loc[rest, "pnl"].sum()) if rest else 0.0
            rec["buy_without_p001_l001"] = float(agg.loc[rest, "buy"].sum()) if rest else 0.0
            rec["n_without"] = len(rest)
            rows.append(rec)
            print(name, min_fix, "L001", rec["L001_selected"], round(rec["L001_pnl"]), "rest", round(rec["pnl_without_p001_l001"]), flush=True)
    pd.DataFrame(rows).to_csv(TABLES / "table_rolling_named_accounts.csv", index=False)


if __name__ == "__main__":
    main()
