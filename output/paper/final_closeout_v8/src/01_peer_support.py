"""Common-support audit of the same-token, similar-price comparison.

The published test kept a row's own return when its cell had fewer than five
rows. This audit drops those rows, rebuilds the three-fixture deletion on what
remains, and does not let a wallet receive its own return. Price bands stay
at 0.05. The published 10,000-draw files are not overwritten.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

def _repo_root() -> Path:
    here = Path(__file__).resolve()
    for candidate in [here, *here.parents]:
        if (candidate / "REPLICATION_ROOT").exists():
            return candidate
    raise RuntimeError("REPLICATION_ROOT marker not found")


import duckdb
import numpy as np
import pandas as pd

ROOT = _repo_root()
OUT = ROOT / "output/paper/final_closeout_v8"
DATA, TABLES = OUT / "data", OUT / "tables"
V8 = ROOT / "output/paper/final_v8_investigation/src"
sys.path.insert(0, str(V8))
from common import COND, KW, SETTLE, WTOK, FLAGS  # noqa: E402

SEED = 20261106
MIN_CELL = 5
REPS = 1000
REPS_SENS = 400


def log(msg: str) -> None:
    print(msg, flush=True)


def load() -> pd.DataFrame:
    con = duckdb.connect()
    con.execute("set memory_limit='6GB'")
    con.execute("set threads=4")
    k = pd.read_parquet(KW, columns=["proxy_wallet", "early_fixtures", "late_fixtures", "early_drop3", "late_drop3"])
    tracked = k.loc[(k.early_fixtures >= 10) & (k.late_fixtures >= 10), ["proxy_wallet"]]
    con.register("tracked", tracked)
    df = con.execute(f"""
        select w.proxy_wallet, w.token_id, c.fixture_id,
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
        where s.status = 'resolved' and w.buy_notional >= 1 and w.buy_shares > 0
          and (cast(strftime(to_timestamp(c.kickoff), '%Y-%m') as varchar) <= '2026-05'
               or cast(strftime(to_timestamp(c.kickoff), '%Y-%m') as varchar) >= '2026-08')
    """).fetchdf()
    con.close()
    df = df[df.win.notna() & df.payout.notna()].copy()
    df["pnl"] = df.sell - df.buy - df.taker_fee.fillna(0) + (df.buy_shares - df.sell_shares) * df.payout
    df["ret"] = df.pnl / df.buy
    price = np.clip(df.buy.to_numpy() / df.buy_shares.to_numpy(), 0, 0.999)
    df["price_band"] = np.floor(price * 20).astype(np.int16)
    med = df.groupby("token_id").buy.transform("median")
    df["size_half"] = (df.buy >= med).astype(np.int8)
    df["maker_heavy"] = ((df.maker_buy_notional.fillna(0) / df.buy) >= 0.5).astype(np.int8)
    df["pre_heavy"] = ((df.pre_buy_notional.fillna(0) / df.buy) >= 0.5).astype(np.int8)
    flags = pd.read_parquet(FLAGS, columns=["proxy_wallet", "is_p001", "is_l001", "is_p5"])
    df = df.merge(flags, on="proxy_wallet", how="left")
    for c in ("is_p001", "is_l001", "is_p5"):
        df[c] = df[c].eq(True)
    df.attrs["k"] = k
    log(f"rows {len(df):,}")
    return df


def cell_codes(df: pd.DataFrame, keys: list[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    codes = df.groupby(keys, sort=False).ngroup().to_numpy(np.int32)
    n_wallets = df.groupby(keys, sort=False).proxy_wallet.transform("nunique").to_numpy()
    n_rows = df.groupby(keys, sort=False).proxy_wallet.transform("size").to_numpy()
    return codes, n_rows, n_wallets


def build_engine(df: pd.DataFrame, matched: np.ndarray):
    """Drop-three engine on a fixed row mask. Unmatched rows contribute nothing."""
    elig_wallet = (df.attrs_early >= 100) & (df.attrs_late >= 100)
    # attrs set outside
    wallets = df.proxy_wallet.drop_duplicates().to_numpy()
    wmap = {w: i for i, w in enumerate(wallets)}
    wi = df.proxy_wallet.map(wmap).to_numpy(np.int32)
    early_n = df.attrs_early_by_wi
    late_n = df.attrs_late_by_wi
    eligible = (early_n >= 100) & (late_n >= 100)
    use = matched & eligible[wi]
    work = pd.DataFrame({"wi": wi[use], "fixture_id": df.fixture_id.to_numpy()[use], "win": df.win.to_numpy()[use]})
    work["slot"] = pd.factorize(pd.Series(list(zip(work.wi, work.fixture_id, work.win))), sort=False)[0].astype(np.int32)
    slot_of = work.slot.to_numpy()
    n_slots = int(work.slot.max()) + 1 if len(work) else 1
    slot_wi = work.groupby("slot").wi.first().to_numpy()
    slot_win = work.groupby("slot").win.first().to_numpy()
    perm = np.argsort(np.where(slot_win == "early", slot_wi, slot_wi + len(wallets)), kind="mergesort")
    win_perm = slot_win[perm]
    wi_perm = slot_wi[perm]
    key = wi_perm + np.where(win_perm == "early", 0, 10_000_000)
    change = np.flatnonzero(np.diff(key)) + 1
    starts = np.r_[0, change]
    ends = np.r_[change, len(perm)]
    seg_wi = wi_perm[starts]
    seg_early = win_perm[starts] == "early"
    row_index = np.flatnonzero(use)
    buy = df.buy.to_numpy(float)[row_index]
    base_ret = df.ret.to_numpy(float)[row_index]

    def survivors(ret_on_used: np.ndarray) -> int:
        pnl = np.zeros(n_slots, float)
        np.add.at(pnl, slot_of, ret_on_used * buy)
        ordered = pnl[perm]
        good_e = np.zeros(len(wallets), dtype=bool)
        good_l = np.zeros(len(wallets), dtype=bool)
        for a, b, w, early in zip(starts, ends, seg_wi, seg_early):
            seg = ordered[a:b]
            if seg.size <= 3:
                continue
            top = np.partition(seg, seg.size - 3)[-3:].sum()
            if seg.sum() - top > 0:
                (good_e if early else good_l)[w] = True
        return int((good_e & good_l & eligible).sum())

    return {
        "survivors": survivors,
        "base_ret": base_ret,
        "buy": buy,
        "wi": wi[row_index],
        "row_index": row_index,
        "observed": survivors(base_ret),
        "n_used": int(use.sum()),
        "eligible_wallets": int(eligible.sum()),
    }


def assign(ret: np.ndarray, wi: np.ndarray, codes: np.ndarray, rng: np.random.Generator, ban: np.ndarray | None) -> tuple[np.ndarray, float]:
    """Permute returns inside cells. A row whose donor is the same wallet, or a banned wallet, is left out."""
    order = np.lexsort((rng.random(len(ret)), codes))
    # order[i] is a donor row in the same cell as sorted position i.
    sorted_pos = np.argsort(codes, kind="mergesort")
    donor = np.empty(len(ret), np.int32)
    donor[sorted_pos] = order
    proposed = ret[donor]
    ok = wi[donor] != wi
    if ban is not None:
        ok &= ~ban[donor]
    out = np.where(ok, proposed, np.nan)
    return out, float((~ok).mean())


def summarise(draws: np.ndarray, observed: int) -> dict:
    draws = np.asarray(draws, float)
    tail = float(np.mean(draws >= observed))
    return {
        "reps": int(draws.size),
        "observed": int(observed),
        "mean": float(draws.mean()),
        "p2_5": float(np.quantile(draws, 0.025)),
        "p97_5": float(np.quantile(draws, 0.975)),
        "share_at_least_observed": tail,
        "monte_carlo_se": float(np.sqrt(tail * (1 - tail) / draws.size)),
    }


def main() -> None:
    DATA.mkdir(parents=True, exist_ok=True)
    TABLES.mkdir(parents=True, exist_ok=True)
    df = load()
    k = df.attrs["k"].set_index("proxy_wallet")
    early_map = k.early_fixtures.to_dict()
    late_map = k.late_fixtures.to_dict()
    # stash per-wallet fixture counts aligned later
    df.attrs_early = df.proxy_wallet.map(early_map).to_numpy()
    df.attrs_late = df.proxy_wallet.map(late_map).to_numpy()
    wallets = df.proxy_wallet.drop_duplicates().to_numpy()
    wmap = {w: i for i, w in enumerate(wallets)}
    early_by = np.zeros(len(wallets))
    late_by = np.zeros(len(wallets))
    for w, i in wmap.items():
        early_by[i] = early_map.get(w, 0)
        late_by[i] = late_map.get(w, 0)
    df.attrs_early_by_wi = early_by
    df.attrs_late_by_wi = late_by

    strict = set(k.index[(k.early_fixtures >= 100) & (k.late_fixtures >= 100) & (k.early_drop3 > 0) & (k.late_drop3 > 0)])
    log(f"strict 28 on the panel: {len(strict)}")

    specs = {
        "price": ["token_id", "price_band"],
        "price_size_execution": ["token_id", "price_band", "size_half", "maker_heavy", "pre_heavy"],
    }
    report = {"seed": SEED, "min_rows": MIN_CELL, "note": "Unmatched rows are omitted. A wallet does not receive its own return."}
    rows_out = []
    rng = np.random.default_rng(SEED)
    named = df.is_p001.to_numpy() | df.is_l001.to_numpy()

    for name, keys in specs.items():
        codes, n_rows, n_wallets = cell_codes(df, keys)
        matched = (n_rows >= MIN_CELL) & (n_wallets >= 2)
        sub = df.loc[df.proxy_wallet.isin(strict)]
        msub = matched[df.proxy_wallet.isin(strict).to_numpy()]
        # contribution of the 28
        pnl = sub.pnl.to_numpy()
        rep = {
            "level": name,
            "rows": int(len(df)),
            "rows_matched": int(matched.sum()),
            "share_rows_matched": float(matched.mean()),
            "distinct_wallets_in_matched_rows": int(df.loc[matched, "proxy_wallet"].nunique()),
            "strict_pnl": float(sub.pnl.sum()),
            "strict_pnl_matched": float(pnl[msub].sum()),
            "strict_pnl_unmatched": float(pnl[~msub].sum()),
            "strict_wallets_with_any_matched_row": int(sub.loc[msub, "proxy_wallet"].nunique()) if msub.any() else 0,
        }
        # fixtures still >=100 in each window using matched rows only
        mm = df.loc[matched & df.proxy_wallet.isin(strict), ["proxy_wallet", "fixture_id", "win"]]
        if len(mm):
            g = mm.groupby(["proxy_wallet", "win"]).fixture_id.nunique().unstack(fill_value=0)
            for col in ("early", "late"):
                if col not in g.columns:
                    g[col] = 0
            rep["strict_still_100_each_window_on_matched_rows"] = int(((g.early >= 100) & (g.late >= 100)).sum())
        else:
            rep["strict_still_100_each_window_on_matched_rows"] = 0
        log(name + " " + json.dumps(rep))

        eng = build_engine(df, matched)
        rep["observed_drop3_matched_only"] = eng["observed"]
        rep["eligible_wallets_activity"] = eng["eligible_wallets"]
        rep["rows_entering_screen"] = eng["n_used"]
        # donor pool: distinct wallets inside matched cells
        rep["donor_wallets"] = int(df.loc[matched, "proxy_wallet"].nunique())
        # one permutation: share that would have been self-donations
        _, self_share = assign(eng["base_ret"], eng["wi"], codes[eng["row_index"]], rng, None)
        rep["share_self_or_invalid_on_one_draw"] = self_share
        log(f"  observed matched-only {eng['observed']} self-share {self_share:.3f}")

        def run(reps: int, ban_rows: np.ndarray | None, label: str) -> dict:
            codes_used = codes[eng["row_index"]]
            ban = None if ban_rows is None else ban_rows[eng["row_index"]]
            draws = []
            t0 = time.time()
            for i in range(reps):
                proposed, _ = assign(eng["base_ret"], eng["wi"], codes_used, rng, ban)
                # omitted rows contribute 0, which is "not in the matched book this draw"
                use_ret = np.where(np.isnan(proposed), 0.0, proposed)
                # A row left out should not add its own profit. Zero is correct.
                draws.append(eng["survivors"](use_ret))
                if (i + 1) % 200 == 0:
                    log(f"  {label} {i+1} {time.time()-t0:.0f}s")
            out = summarise(np.asarray(draws), eng["observed"])
            out["label"] = label
            pd.DataFrame({"survivors": draws}).to_parquet(DATA / f"peer_support_{label}.parquet", index=False)
            return out

        if name == "price":
            rep["sim_no_self"] = run(REPS, None, "price_matched_only")
            rep["sim_no_self_ex_named_donors"] = run(REPS_SENS, named, "price_matched_ex_p001_l001_donors")
        else:
            rep["sim_no_self"] = run(REPS_SENS, None, "execution_matched_only")
        rows_out.append(rep)
        report[name] = rep

    (DATA / "peer_common_support.json").write_text(json.dumps(report, indent=2, default=float))
    flat = []
    for rep in rows_out:
        flat.append({k: v for k, v in rep.items() if not isinstance(v, dict)})
        for key in ("sim_no_self", "sim_no_self_ex_named_donors"):
            if key in rep:
                row = {"level": rep["level"], "sim": key}
                row.update(rep[key])
                flat.append(row)
    pd.DataFrame(flat).to_csv(TABLES / "table_peer_common_support.csv", index=False)
    log("peer support done")


if __name__ == "__main__":
    main()
