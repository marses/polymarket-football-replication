"""Exact common-support test: eligibility is 100 matched fixtures in each window.

The earlier redraw kept the original fixture-count eligibility and only
replaced the profit. This one rebuilds the screen on the matched rows.
A wallet does not receive its own return. The price band stays at 0.05.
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

HERE = _repo_root() / "output/paper/final_closeout_v8/src"
OUT = HERE.parent
spec = importlib.util.spec_from_file_location("peer", HERE / "01_peer_support.py")
peer = importlib.util.module_from_spec(spec)
spec.loader.exec_module(peer)

SEED = 20261106
REPS = 1000


def main() -> None:
    df = peer.load()
    k = df.attrs["k"].set_index("proxy_wallet")
    strict = set(k.index[(k.early_fixtures >= 100) & (k.late_fixtures >= 100) & (k.early_drop3 > 0) & (k.late_drop3 > 0)])
    codes, n_rows, n_wallets = peer.cell_codes(df, ["token_id", "price_band"])
    matched = (n_rows >= 5) & (n_wallets >= 2)
    sub = df.loc[matched, ["proxy_wallet", "fixture_id", "win", "buy", "ret"]].copy()
    sub.attrs.clear()
    code = codes[matched]
    fix = pd.DataFrame({
        "proxy_wallet": sub.proxy_wallet.to_numpy(),
        "fixture_id": sub.fixture_id.to_numpy(),
        "win": sub.win.to_numpy(),
        "buy": sub.buy.to_numpy(float),
        "pnl": (sub.ret.to_numpy(float) * sub.buy.to_numpy(float)),
    })
    fix = fix.groupby(["proxy_wallet", "fixture_id", "win"], as_index=False).sum(numeric_only=True)
    counts = fix.groupby(["proxy_wallet", "win"]).fixture_id.nunique().unstack(fill_value=0)
    for col in ("early", "late"):
        if col not in counts.columns:
            counts[col] = 0
    eligible = counts.index[(counts.early >= 100) & (counts.late >= 100)]
    eligible = list(eligible)
    elig_set = set(eligible)
    strict_elig = [w for w in eligible if w in strict]

    def screen(pnl_frame: pd.DataFrame, universe: list) -> int:
        good = 0
        for w in universe:
            ok = True
            for win in ("early", "late"):
                seg = pnl_frame.loc[(pnl_frame.proxy_wallet == w) & (pnl_frame.win == win), "pnl"].to_numpy()
                if seg.size <= 3 or seg.sum() - np.partition(seg, seg.size - 3)[-3:].sum() <= 0:
                    ok = False
                    break
            good += int(ok)
        return good

    observed_all = screen(fix, eligible)
    observed_strict = screen(fix, strict_elig)
    print(f"eligible {len(eligible)} strict among them {len(strict_elig)} observed all {observed_all} observed strict {observed_strict}", flush=True)

    work = pd.DataFrame({
        "proxy_wallet": sub.proxy_wallet.to_numpy(),
        "fixture_id": sub.fixture_id.to_numpy(),
        "win": sub.win.to_numpy(),
        "buy": sub.buy.to_numpy(float),
        "ret": sub.ret.to_numpy(float),
        "code": code,
    })
    work = work.loc[work.proxy_wallet.isin(elig_set)].copy()
    # attach fixture key
    wallets = work.proxy_wallet.drop_duplicates().tolist()
    wmap = {w: i for i, w in enumerate(wallets)}
    work["wi"] = work.proxy_wallet.map(wmap).to_numpy(np.int32)
    ret = work.ret.to_numpy(float)
    buy = work.buy.to_numpy(float)
    wi = work.wi.to_numpy(np.int32)
    codes_u = work.code.to_numpy(np.int32)
    # fixture slots
    fix_key = work.groupby(["wi", "fixture_id", "win"], sort=False).ngroup().to_numpy(np.int32)
    work["slot"] = fix_key
    meta = work.groupby("slot").agg(wi=("wi", "first"), win=("win", "first"))
    slot_wi = meta.wi.to_numpy()
    slot_win = meta.win.to_numpy()
    n_slots = int(work.slot.max()) + 1
    order = np.argsort(np.where(slot_win == "early", slot_wi, slot_wi + len(wallets)), kind="mergesort")
    key = slot_wi[order] + np.where(slot_win[order] == "early", 0, 10_000_000)
    change = np.flatnonzero(np.diff(key)) + 1
    starts = np.r_[0, change]
    ends = np.r_[change, len(order)]
    seg_wi = slot_wi[order][starts]
    seg_early = slot_win[order][starts] == "early"
    strict_idx = np.array([wmap[w] for w in strict_elig], np.int32)
    elig_idx = np.arange(len(wallets))

    def count(ret_draw: np.ndarray, universe_idx: np.ndarray) -> int:
        pnl = np.zeros(n_slots)
        np.add.at(pnl, work.slot.to_numpy(), ret_draw * buy)
        ordered = pnl[order]
        good_e = np.zeros(len(wallets), dtype=bool)
        good_l = np.zeros(len(wallets), dtype=bool)
        for a, b, w, early in zip(starts, ends, seg_wi, seg_early):
            seg = ordered[a:b]
            if seg.size <= 3:
                continue
            top = np.partition(seg, seg.size - 3)[-3:].sum()
            if seg.sum() - top > 0:
                (good_e if early else good_l)[w] = True
        return int((good_e & good_l)[universe_idx].sum())

    base = count(ret, elig_idx)
    base_s = count(ret, strict_idx)
    print(f"engine observed all {base} strict {base_s}", flush=True)
    rng = np.random.default_rng(SEED)
    draws_all = np.empty(REPS, np.int32)
    draws_strict = np.empty(REPS, np.int32)
    for i in range(REPS):
        proposed, _ = peer.assign(ret, wi, codes_u, rng, None)
        use_ret = np.where(np.isnan(proposed), 0.0, proposed)
        draws_all[i] = count(use_ret, elig_idx)
        draws_strict[i] = count(use_ret, strict_idx)
        if (i + 1) % 200 == 0:
            print(f"  {i+1}", flush=True)

    def pack(draws, observed):
        tail = float(np.mean(draws >= observed))
        return {
            "reps": int(REPS),
            "observed": int(observed),
            "mean": float(draws.mean()),
            "p2_5": float(np.quantile(draws, 0.025)),
            "p97_5": float(np.quantile(draws, 0.975)),
            "share_at_least_observed": tail,
            "monte_carlo_se": float(np.sqrt(tail * (1 - tail) / REPS)),
        }

    doc = {
        "seed": SEED,
        "eligible_wallets_100_matched_fixtures_each_window": len(eligible),
        "original_28_inside_that_set": len(strict_elig),
        "screen_on_all_eligible": pack(draws_all, base),
        "screen_on_the_original_28_who_still_qualify": pack(draws_strict, base_s),
        "note": "Eligibility is fixed from matched rows and does not change across draws. Returns are reassigned inside token-and-price cells. A self-donation is omitted rather than repaired.",
    }
    print(json.dumps(doc, indent=2))
    (OUT / "data" / "peer_exact_support.json").write_text(json.dumps(doc, indent=2))
    pd.DataFrame({"all_eligible": draws_all, "original_28_subset": draws_strict}).to_parquet(
        OUT / "data" / "peer_exact_support.parquet", index=False
    )


if __name__ == "__main__":
    main()
