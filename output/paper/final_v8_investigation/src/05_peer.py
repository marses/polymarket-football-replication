"""Same-match peer comparisons at four nested levels.

The return on a row is reassigned inside a cell, the wallet's fixture profit is
rebuilt, and the drop-three screen is applied again. Activity is the observed
fixture count: reassignment changes the return, not which matches were traded.
Cells with fewer than five rows keep their own return. The calipers are not
widened after the result is seen.

Levels, fixed in advance:
1. Same fixture. Any contract in that match.
2. Same token. The same outcome of the same binary market.
3. Same token and a 0.05-wide entry-price band.
4. Same token, that price band, the same size half inside the token, and the
   same maker-heavy and pre-match-heavy flags.

A same-condition cell is reported only as an audit. A condition is the binary
market, so that cell mixes the two outcomes.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import COND, DATA, KW, SETTLE, TABLES, WTOK  # noqa: E402

SEED = 20261105
MIN_CELL = 5


def log(msg: str) -> None:
    print(msg, flush=True)


def main() -> None:
    DATA.mkdir(parents=True, exist_ok=True)
    TABLES.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    con.execute("set memory_limit='5GB'")
    con.execute("set threads=4")
    k = pd.read_parquet(KW, columns=["proxy_wallet", "early_fixtures", "late_fixtures"])
    tracked = k.loc[(k.early_fixtures >= 10) & (k.late_fixtures >= 10), ["proxy_wallet"]]
    elig = set(k.loc[(k.early_fixtures >= 100) & (k.late_fixtures >= 100), "proxy_wallet"])
    con.register("tracked", tracked)
    log(f"tracked {len(tracked):,} eligible at 100 {len(elig):,}")
    df = con.execute(f"""
        select w.proxy_wallet, w.token_id, w.condition_id, c.fixture_id,
               case when cast(strftime(to_timestamp(c.kickoff), '%Y-%m') as varchar) <= '2026-05' then 'early'
                    when cast(strftime(to_timestamp(c.kickoff), '%Y-%m') as varchar) >= '2026-08' then 'late'
               end as win,
               w.buy_notional buy, w.sell_notional sell, w.buy_shares, w.sell_shares,
               w.taker_fee, w.maker_buy_notional, w.pre_buy_notional,
               case when w.token_id = s.token_0 then s.payout_0
                    when w.token_id = s.token_1 then s.payout_1 end payout
        from '{WTOK}' w
        join tracked t on t.proxy_wallet = w.proxy_wallet
        join '{COND}' c on c.condition_id = w.condition_id
        join '{SETTLE}' s on s.condition_id = w.condition_id
        where s.status = 'resolved'
          and w.buy_notional >= 1
          and (cast(strftime(to_timestamp(c.kickoff), '%Y-%m') as varchar) <= '2026-05'
               or cast(strftime(to_timestamp(c.kickoff), '%Y-%m') as varchar) >= '2026-08')
    """).fetchdf()
    con.close()
    df = df[df.win.notna() & df.payout.notna()].copy()
    df["pnl"] = df.sell - df.buy - df.taker_fee.fillna(0) + (df.buy_shares - df.sell_shares) * df.payout
    df["ret"] = df.pnl / df.buy
    price = np.where(df.buy_shares > 0, df.buy / df.buy_shares, np.nan)
    df["price_band"] = np.floor(np.clip(price, 0, 0.999) * 20).astype(np.int16)
    med = df.groupby("token_id").buy.transform("median")
    df["size_half"] = (df.buy >= med).astype(np.int8)
    df["maker_heavy"] = ((df.maker_buy_notional.fillna(0) / df.buy) >= 0.5).astype(np.int8)
    df["pre_heavy"] = ((df.pre_buy_notional.fillna(0) / df.buy) >= 0.5).astype(np.int8)
    log(f"token rows {len(df):,}")

    wallets = df.proxy_wallet.drop_duplicates().to_numpy()
    wmap = {w: i for i, w in enumerate(wallets)}
    df["wi"] = df.proxy_wallet.map(wmap).astype(np.int32)
    eligible = np.zeros(len(wmap), dtype=bool)
    for w, i in wmap.items():
        if w in elig:
            eligible[i] = True
    elig_row = eligible[df.wi.to_numpy()]
    log(f"eligible rows {int(elig_row.sum()):,}")

    # Fixture slots for eligible rows only, split by window so drop-three is per window.
    work = df.loc[elig_row, ["wi", "fixture_id", "win"]].copy()
    work["slot"] = pd.factorize(pd.Series(list(zip(work.wi, work.fixture_id, work.win))), sort=False)[0].astype(np.int32)
    slot_of_row = np.full(len(df), -1, np.int32)
    slot_of_row[np.flatnonzero(elig_row)] = work.slot.to_numpy()
    n_slots = int(work.slot.max()) + 1
    slot_wi = work.groupby("slot").wi.first().to_numpy()
    slot_win = work.groupby("slot").win.first().to_numpy()
    # Segments of slots belonging to one wallet in one window. Sort slots.
    order_slots = np.argsort(np.where(slot_win == "early", slot_wi, slot_wi + len(wmap)), kind="mergesort")
    # Build (wi, window, start, end) on the permuted slot index space. We'll gather pnl into that order.
    perm = order_slots
    win_perm = slot_win[perm]
    wi_perm = slot_wi[perm]
    key = wi_perm + np.where(win_perm == "early", 0, 10_000_000)
    change = np.flatnonzero(np.diff(key)) + 1
    starts = np.r_[0, change]
    ends = np.r_[change, len(perm)]
    seg_wi = wi_perm[starts]
    seg_early = win_perm[starts] == "early"

    buy = df.buy.to_numpy(float)
    ret = df.ret.to_numpy(float)
    wi = df.wi.to_numpy()

    def survivors(shuffled_ret):
        pnl = np.zeros(n_slots, float)
        m = elig_row
        np.add.at(pnl, slot_of_row[m], shuffled_ret[m] * buy[m])
        ordered = pnl[perm]
        good_e = np.zeros(len(wmap), dtype=bool)
        good_l = np.zeros(len(wmap), dtype=bool)
        for a, b, w, early in zip(starts, ends, seg_wi, seg_early):
            seg = ordered[a:b]
            if seg.size <= 3:
                continue
            top = np.partition(seg, seg.size - 3)[-3:].sum()
            if seg.sum() - top > 0:
                (good_e if early else good_l)[w] = True
        return int((good_e & good_l & eligible).sum())

    observed = survivors(ret)
    log(f"observed drop-three survivors at 100, from the token ledger: {observed}")

    levels = {
        "same_fixture": ["fixture_id"],
        "same_token": ["token_id"],
        "same_token_price": ["token_id", "price_band"],
        "same_token_price_size_execution": ["token_id", "price_band", "size_half", "maker_heavy", "pre_heavy"],
        "audit_same_condition_mixes_outcomes": ["condition_id"],
    }
    rng = np.random.default_rng(SEED)
    rows = []
    # Ten thousand draws on the two broad comparisons if a rep is under a third
    # of a second. The tighter cells use two thousand. Five full levels at ten
    # thousand would not finish in this pass.
    targets = {
        "same_fixture": None,
        "same_token": None,
        "same_token_price": 2000,
        "same_token_price_size_execution": 2000,
        "audit_same_condition_mixes_outcomes": 1000,
    }
    for name, keys in levels.items():
        codes = df.groupby(keys, sort=False).ngroup().to_numpy(np.int32)
        counts = np.bincount(codes)
        can = counts[codes] >= MIN_CELL
        support = float(can.mean())
        sorted_pos = np.argsort(codes, kind="mergesort")
        log(f"{name} support {support:.3f}")
        sims = []

        def one():
            proposed = np.empty(len(ret))
            order = np.lexsort((rng.random(len(ret)), codes))
            proposed[sorted_pos] = ret[order]
            shuffled = np.where(can, proposed, ret)
            return survivors(shuffled)

        target = targets[name]
        if target is None:
            t0 = time.time()
            for _ in range(10):
                sims.append(one())
            per = (time.time() - t0) / 10
            target = 10000 if per <= 0.30 else (4000 if per <= 0.70 else 2000)
            log(f"  {per:.3f}s/rep, target {target}")
        while len(sims) < target:
            sims.append(one())
            if len(sims) % 500 == 0:
                log(f"  {name} {len(sims)}")
        sims = np.asarray(sims)
        tail = float((sims >= observed).mean())
        rows.append({
            "level": name,
            "rows": int(len(df)),
            "share_of_rows_in_a_cell_of_at_least_5": support,
            "observed": int(observed),
            "reps": int(len(sims)),
            "sim_mean": float(sims.mean()),
            "sim_p2_5": float(np.quantile(sims, 0.025)),
            "sim_p97_5": float(np.quantile(sims, 0.975)),
            "share_at_least_observed": tail,
            "monte_carlo_se": float(np.sqrt(tail * (1 - tail) / len(sims))),
            "seed": SEED,
        })
        pd.DataFrame({"level": name, "survivors": sims}).to_parquet(DATA / f"peer_{name}.parquet", index=False)
        pd.DataFrame(rows).to_csv(TABLES / "table_peer_token.csv", index=False)
        log(f"  {name} mean {sims.mean():.2f} tail {tail:.4f}")
    (DATA / "peer_token_meta.json").write_text(json.dumps({
        "observed_token_ledger": int(observed),
        "eligible_wallets_100": int(len(elig)),
        "price_band": "0.05 wide, floor(price*20), fixed before the runs",
        "min_cell": MIN_CELL,
        "activity": "Observed fixture counts. Return reassignment does not change which fixtures a wallet traded.",
        "seed": SEED,
    }, indent=2))
    log("peer done")


if __name__ == "__main__":
    main()
