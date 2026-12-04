"""One-pass diagnostics that the main peer script did not store.

Counts how many of the original 28 still clear the 100-fixture floor and the
three-fixture deletion on matched rows only, and how often one wallet
contributes several rows to the same price cell.
"""
from __future__ import annotations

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

HERE = _repo_root() / "output/paper/final_closeout_v8/src"
sys.path.insert(0, str(HERE))
import importlib.util

spec = importlib.util.spec_from_file_location("peer", HERE / "01_peer_support.py")
peer = importlib.util.module_from_spec(spec)
spec.loader.exec_module(peer)

OUT = _repo_root() / "output/paper/final_closeout_v8/data"


def main() -> None:
    df = peer.load()
    k = df.attrs["k"].set_index("proxy_wallet")
    strict = k.index[(k.early_fixtures >= 100) & (k.late_fixtures >= 100) & (k.early_drop3 > 0) & (k.late_drop3 > 0)]
    codes, n_rows, n_wallets = peer.cell_codes(df, ["token_id", "price_band"])
    matched = (n_rows >= 5) & (n_wallets >= 2)
    sub = df.loc[matched].copy()
    sub["code"] = codes[matched]
    # dependence: rows of the same wallet inside one cell
    cell_w = sub.groupby(["code", "proxy_wallet"]).size().reset_index(name="n")
    multi = cell_w[cell_w.n > 1]
    dep = {
        "matched_rows": int(matched.sum()),
        "cells": int(sub["code"].nunique()),
        "wallet_cells": int(len(cell_w)),
        "wallet_cells_with_repeat_rows": int(len(multi)),
        "share_wallet_cells_with_repeat_rows": float(len(multi) / max(len(cell_w), 1)),
        "median_rows_per_wallet_in_cell": float(cell_w.n.median()),
        "p90_rows_per_wallet_in_cell": float(cell_w.n.quantile(0.9)),
    }
    # drop-three on matched fixtures, restricted to wallets that still have 100 matched fixtures each window
    mm = sub.groupby(["proxy_wallet", "fixture_id", "win"], as_index=False).pnl.sum()
    counts = mm.groupby(["proxy_wallet", "win"]).fixture_id.nunique().unstack(fill_value=0)
    for col in ("early", "late"):
        if col not in counts.columns:
            counts[col] = 0
    keep = counts.index[(counts.early >= 100) & (counts.late >= 100)]
    n_pass = 0
    profits = []
    for w in keep:
        ok = True
        total = 0.0
        for win in ("early", "late"):
            seg = mm.loc[(mm.proxy_wallet == w) & (mm.win == win), "pnl"].to_numpy()
            total += float(seg.sum())
            if seg.size <= 3 or seg.sum() - np.partition(seg, seg.size - 3)[-3:].sum() <= 0:
                ok = False
        if ok:
            n_pass += 1
        profits.append(total)
    strict_set = set(strict)
    of_strict = [w for w in keep if w in strict_set]
    n_strict_pass = 0
    strict_pnl = 0.0
    for w, total in zip(keep, profits):
        if w not in strict_set:
            continue
        seg_ok = True
        for win in ("early", "late"):
            seg = mm.loc[(mm.proxy_wallet == w) & (mm.win == win), "pnl"].to_numpy()
            if seg.size <= 3 or seg.sum() - np.partition(seg, seg.size - 3)[-3:].sum() <= 0:
                seg_ok = False
        if seg_ok:
            n_strict_pass += 1
        strict_pnl += total
    dep.update({
        "original_28_still_100_and_drop3_both": int(n_strict_pass),
        "matched_club_pnl_of_those_16": float(strict_pnl),
    })
    dep.update({
        "wallets_with_100_matched_fixtures_each_window": int(len(keep)),
        "of_which_original_28": int(len(of_strict)),
        "drop3_positive_both_windows_among_those_wallets": int(n_pass),
        "matched_club_pnl_of_those_wallets": float(np.sum(profits)),
    })
    print(json.dumps(dep, indent=2))
    (OUT / "peer_support_dependence.json").write_text(json.dumps(dep, indent=2))


if __name__ == "__main__":
    main()
