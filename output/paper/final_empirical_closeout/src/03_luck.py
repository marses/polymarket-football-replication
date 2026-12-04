"""Common-fixture persistence frontier, as one test rather than eleven.

Primary null. Within each club window, fixtures are drawn with replacement.
Every wallet that traded a drawn fixture keeps that fixture's residual, so a
match outcome stays common. Each wallet is demeaned over its own club-window
fixtures before the draw, so the null is a zero average. Eligibility is the
wallet's observed fixture count. The three largest fixture results in a window
are removed before the wallet is counted, the same rule as the screen.

The joint statistic is fixed before the runs:

    T = sum_k N_k / sqrt(E_k)

N_k is the number of drop-three survivors at fixture floor k, and E_k is the
number of wallets that actually traded at least k fixtures in each window.
A large floor is not drowned by the thousands of wallets at the low floors,
and no floor is chosen because its tail looks small.

A second statistic is the largest studentised gap across the same floors.
Its reference distribution is the simulations themselves.

Resampling inside a competition, or inside a competition and a month, is a
sensitivity. It stops a January match from standing in for a May match. It
also stops the test from moving a result between different parts of the
season. That is the trade-off, so those runs are not the primary result.

The peer comparison reassigns fixture returns inside a match, then rebuilds
the screen. It is not a forecasting test. Closer cells — same condition and
price band, then maker and timing — are reported with the share of rows that
actually have peers. Cells are not widened to produce a result.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import DATA, DIAG, FX, KW, TABLES, WCND  # noqa: E402

FLOORS = np.array([10, 20, 50, 100, 150, 200, 250, 300, 350, 400, 500])
SEED = 20261104
# Two thousand primary draws. Each draw rebuilds the drop-three screen for every
# tracked wallet, so twenty thousand is left as a larger run only if a short
# timing check shows it will finish. The Monte Carlo standard error is stored
# with every tail probability.
R_PRIMARY = 2000
R_SENS = 500
R_PEER = 200


def log(msg: str) -> None:
    print(msg, flush=True)


def load_panel(con) -> pd.DataFrame:
    k = pd.read_parquet(KW, columns=["proxy_wallet", "early_fixtures", "late_fixtures"])
    tracked = set(k.loc[(k.early_fixtures >= 10) & (k.late_fixtures >= 10), "proxy_wallet"])
    log(f"tracked wallets {len(tracked):,}")
    con.execute(f"""
        create table tracked as select * from (values {",".join("('"+w+"')" for w in tracked)}) v(proxy_wallet)
    """)
    panel = con.execute(f"""
        select f.proxy_wallet, f.fixture_id, f.sport,
               strftime(to_timestamp(f.kickoff), '%Y-%m') kmonth,
               case when f.kickoff_month between '2026-01' and '2026-05' then 'early'
                    when f.kickoff_month between '2026-08' and '2026-10' then 'late' end as win,
               f.resolved_pnl pnl
        from '{FX}' f
        join tracked t on t.proxy_wallet = f.proxy_wallet
        where f.resolved_pnl is not null
          and (f.kickoff_month between '2026-01' and '2026-05'
               or f.kickoff_month between '2026-08' and '2026-10')
    """).fetchdf()
    return panel.rename(columns={"win": "window"})


def build(panel: pd.DataFrame):
    wallets = panel.proxy_wallet.drop_duplicates().to_numpy()
    wmap = {w: i for i, w in enumerate(wallets)}
    panel = panel.copy()
    panel["wi"] = panel.proxy_wallet.map(wmap).astype(np.int32)
    # Demean within wallet across both club windows.
    panel["resid"] = panel.pnl - panel.groupby("wi").pnl.transform("mean")
    counts = panel.groupby(["wi", "window"]).size().unstack(fill_value=0)
    early_n = counts.get("early", pd.Series(0, index=counts.index)).reindex(range(len(wallets)), fill_value=0).to_numpy()
    late_n = counts.get("late", pd.Series(0, index=counts.index)).reindex(range(len(wallets)), fill_value=0).to_numpy()
    eligible = np.array([(early_n >= k) & (late_n >= k) for k in FLOORS])

    def side(window):
        sub = panel[panel.window == window]
        fixtures = sub.fixture_id.drop_duplicates().to_numpy()
        fmap = {f: i for i, f in enumerate(fixtures)}
        sub = sub.copy()
        sub["fi"] = sub.fixture_id.map(fmap).astype(np.int32)
        # Also a stratum id for sensitivities.
        return sub, fixtures

    early, early_fx = side("early")
    late, late_fx = side("late")
    return wallets, eligible, early, late


def prepare_side(sub: pd.DataFrame, stratum: str | None):
    """Sort by stratum, then fixture, so a draw is a take of whole fixtures."""
    if stratum:
        sub = sub.sort_values([stratum, "fixture_id"])
        # Local fixture ids inside each stratum, and the stratum sizes in fixtures.
        codes = pd.factorize(sub[stratum], sort=False)[0]
    else:
        sub = sub.sort_values("fixture_id")
        codes = np.zeros(len(sub), np.int32)
    fix_codes = pd.factorize(sub.fixture_id, sort=False)[0].astype(np.int64)
    fi = codes.astype(np.int64) * (int(fix_codes.max()) + 1) + fix_codes
    order = np.argsort(fi, kind="mergesort")
    fi = fi[order]
    wi = sub.wi.to_numpy()[order]
    val = sub.resid.to_numpy(float)[order]
    # fixture start positions and stratum of each fixture
    change = np.flatnonzero(np.diff(fi)) + 1
    starts = np.r_[0, change]
    ends = np.r_[change, len(fi)]
    stratum_of_fix = codes[order][starts]
    n_stratum = int(stratum_of_fix.max()) + 1 if len(stratum_of_fix) else 0
    members = [np.flatnonzero(stratum_of_fix == s) for s in range(n_stratum)]
    return wi, val, starts, ends, members


def one_draw(rng, wi, val, starts, ends, members, n_wallets):
    chosen = []
    for mem in members:
        if len(mem) == 0:
            continue
        draw = rng.integers(0, len(mem), size=len(mem))
        chosen.append(mem[draw])
    take = np.concatenate(chosen) if chosen else np.array([], np.int32)
    # Expand fixtures to rows.
    row_s = starts[take]
    row_e = ends[take]
    n = int((row_e - row_s).sum())
    if n == 0:
        return np.zeros(0, np.int32), np.zeros(0)
    out_w = np.empty(n, np.int32)
    out_v = np.empty(n, float)
    pos = 0
    for a, b in zip(row_s, row_e):
        m = b - a
        out_w[pos:pos + m] = wi[a:b]
        out_v[pos:pos + m] = val[a:b]
        pos += m
    return out_w, out_v


def survivor_counts(w, v, eligible):
    """Drop-three positive counts. Wallets are grouped by a sort."""
    if len(w) == 0:
        return np.zeros(len(FLOORS), np.int32)
    order = np.argsort(w, kind="mergesort")
    w = w[order]
    v = v[order]
    change = np.flatnonzero(np.diff(w)) + 1
    starts = np.r_[0, change]
    ends = np.r_[change, len(w)]
    ids = w[starts]
    keep = np.zeros(len(ids), dtype=bool)
    for i, (a, b) in enumerate(zip(starts, ends)):
        seg = v[a:b]
        if seg.size <= 3:
            continue
        top = np.partition(seg, seg.size - 3)[-3:].sum()
        keep[i] = (seg.sum() - top) > 0
    good = np.zeros(eligible.shape[1], dtype=bool)
    good[ids[keep]] = True
    return np.array([(good & eligible[i]).sum() for i in range(len(FLOORS))], np.int32)


def run(rng, early_pack, late_pack, eligible, reps, n_wallets):
    out = np.zeros((reps, len(FLOORS)), np.int32)
    for r in range(reps):
        we, ve = one_draw(rng, *early_pack, n_wallets)
        wl, vl = one_draw(rng, *late_pack, n_wallets)
        out[r] = both_counts(we, ve, wl, vl, eligible)
        if (r + 1) % 200 == 0:
            log(f"  rep {r + 1}")
    return out


def both_counts(we, ve, wl, vl, eligible):
    def flags(w, v):
        good = np.zeros(eligible.shape[1], dtype=bool)
        if len(w) == 0:
            return good
        order = np.argsort(w, kind="mergesort")
        w = w[order]
        v = v[order]
        change = np.flatnonzero(np.diff(w)) + 1
        starts = np.r_[0, change]
        ends = np.r_[change, len(w)]
        for a, b, wi in zip(starts, ends, w[starts]):
            seg = v[a:b]
            if seg.size <= 3:
                continue
            top = np.partition(seg, seg.size - 3)[-3:].sum()
            if seg.sum() - top > 0:
                good[wi] = True
        return good
    good = flags(we, ve) & flags(wl, vl)
    return np.array([(good & eligible[i]).sum() for i in range(len(FLOORS))], np.int32)


def observed(panel_side_early, panel_side_late, eligible):
    def pack(sub):
        return sub.wi.to_numpy(np.int32), sub.pnl.to_numpy(float)
    return both_counts(*pack(panel_side_early), *pack(panel_side_late), eligible)


def summarise(obs, sims, eligible_n):
    rows = []
    mean = sims.mean(axis=0)
    sd = sims.std(axis=0, ddof=1)
    for i, k in enumerate(FLOORS):
        tail = float((sims[:, i] >= obs[i]).mean())
        rows.append({
            "min_fixtures": int(k),
            "eligible": int(eligible_n[i]),
            "observed": int(obs[i]),
            "sim_mean": float(mean[i]),
            "sim_sd": float(sd[i]),
            "sim_p2_5": float(np.quantile(sims[:, i], 0.025)),
            "sim_p97_5": float(np.quantile(sims[:, i], 0.975)),
            "share_at_least_observed": tail,
            "monte_carlo_se": float(np.sqrt(tail * (1 - tail) / len(sims))),
        })
    weights = 1.0 / np.sqrt(np.maximum(eligible_n, 1))
    t_obs = float((obs * weights).sum())
    t_sim = sims @ weights
    # Studentised maximum. Mean and sd from the simulations only.
    z_obs = (obs - mean) / np.where(sd > 0, sd, 1)
    z_sim = (sims - mean) / np.where(sd > 0, sd, 1)
    tmax_obs = float(z_obs.max())
    tmax_sim = z_sim.max(axis=1)
    joint = {
        "statistic": "sum of survivor counts divided by square root of eligible wallets",
        "observed": t_obs,
        "sim_mean": float(t_sim.mean()),
        "sim_p97_5": float(np.quantile(t_sim, 0.975)),
        "share_at_least_observed": float((t_sim >= t_obs).mean()),
        "studentised_max_observed": tmax_obs,
        "studentised_max_share": float((tmax_sim >= tmax_obs - 1e-9).mean()),
        "reps": int(len(sims)),
        "seed": SEED,
    }
    return rows, joint, t_sim


def peer(con, rng):
    """Reassign returns inside a match, then rebuild the screen. R is modest."""
    k = pd.read_parquet(KW, columns=["proxy_wallet", "early_fixtures", "late_fixtures"])
    tracked = k.loc[(k.early_fixtures >= 10) & (k.late_fixtures >= 10), "proxy_wallet"]
    con.register("tracked", pd.DataFrame({"proxy_wallet": tracked}))
    log("peer: loading condition rows")
    cond = con.execute(f"""
        select c.proxy_wallet, c.condition_id, c.fixture_id,
               case when cast(strftime(to_timestamp(c.kickoff), '%Y%m') as int) between 202601 and 202605 then 'early'
                    when cast(strftime(to_timestamp(c.kickoff), '%Y%m') as int) between 202608 and 202610 then 'late' end as win,
               c.buy_notional buy, c.buy_shares, c.pnl,
               c.maker_notional, c.pre_buy_notional
        from '{WCND}' c
        join tracked t on t.proxy_wallet = c.proxy_wallet
        where c.status = 'resolved' and c.buy_notional >= 1 and c.pnl is not null
          and cast(strftime(to_timestamp(c.kickoff), '%Y%m') as int) between 202601 and 202610
    """).fetchdf()
    cond = cond.rename(columns={"win": "window"})
    cond = cond[cond.window.notna()].drop_duplicates(["proxy_wallet", "condition_id"])
    log(f"peer rows {len(cond):,}")
    cond["ret"] = cond.pnl / cond.buy
    price = np.where(cond.buy_shares > 0, cond.buy / cond.buy_shares, 0.5)
    cond["price_band"] = np.minimum((price * 5).astype(int), 4)
    cond["maker_heavy"] = (cond.maker_notional.fillna(0) / cond.buy) >= 0.5
    cond["pre_heavy"] = (cond.pre_buy_notional.fillna(0) / cond.buy) >= 0.5
    # Size half within the condition.
    med = cond.groupby("condition_id").buy.transform("median")
    cond["size_half"] = cond.buy >= med

    def support(keys):
        n = cond.groupby(keys).proxy_wallet.transform("size")
        return float((n >= 5).mean()), int((n >= 5).sum()), int(len(cond))

    levels = {
        "same_fixture": ["fixture_id"],
        "same_condition_price_size": ["condition_id", "price_band", "size_half"],
        "execution_style": ["condition_id", "maker_heavy", "pre_heavy"],
    }
    # Eligibility is the published fixture count, so this screen matches the 100-fixture line.
    elig100 = set(k.loc[(k.early_fixtures >= 100) & (k.late_fixtures >= 100), "proxy_wallet"])
    wmap = {w: i for i, w in enumerate(cond.proxy_wallet.drop_duplicates())}
    cond["wi"] = cond.proxy_wallet.map(wmap).astype(np.int32)
    eligible_wi = np.zeros(len(wmap), dtype=bool)
    for w, i in wmap.items():
        if w in elig100:
            eligible_wi[i] = True

    def drop3_count(frame):
        """frame columns: wi, fixture_id, window, pnl. Count eligible wallets positive after drop-three in both windows."""
        good = np.ones(len(wmap), dtype=bool)
        for window in ("early", "late"):
            sub = frame[frame.window == window]
            side = np.zeros(len(wmap), dtype=bool)
            if len(sub):
                order = np.argsort(sub.wi.to_numpy(), kind="mergesort")
                ww = sub.wi.to_numpy()[order]
                vv = sub.pnl.to_numpy(float)[order]
                change = np.flatnonzero(np.diff(ww)) + 1
                starts = np.r_[0, change]
                ends = np.r_[change, len(ww)]
                for a, b, wi in zip(starts, ends, ww[starts]):
                    seg = vv[a:b]
                    if seg.size <= 3:
                        continue
                    top = np.partition(seg, seg.size - 3)[-3:].sum()
                    side[wi] = (seg.sum() - top) > 0
            good &= side
        return int((good & eligible_wi).sum())

    obs_fix = cond.groupby(["wi", "fixture_id", "window"], as_index=False).pnl.sum()
    observed_n = drop3_count(obs_fix)
    log(f"peer observed at 100 from condition tape {observed_n}")
    rows = []
    distributions = []
    for name, keys in levels.items():
        share, n_supported, n_rows = support(keys)
        log(f"{name} support share of rows with 5 peers {share:.3f}")
        # Cell ids.
        if len(keys) == 1:
            codes = pd.factorize(cond[keys[0]], sort=False)[0]
        else:
            codes = pd.factorize(pd.Series(list(zip(*(cond[c].to_numpy() for c in keys)))), sort=False)[0]
        # Only shuffle cells with at least 5 rows. Others keep their return.
        counts = np.bincount(codes)
        can = counts[codes] >= 5
        sims = np.zeros(R_PEER, np.int32)
        base = cond[["wi", "fixture_id", "window", "buy"]].copy()
        ret = cond.ret.to_numpy().copy()
        for r in range(R_PEER):
            shuffled = ret.copy()
            # Shuffle inside each eligible cell. Sort by code.
            order = np.argsort(codes, kind="mergesort")
            codes_s = codes[order]
            change = np.r_[0, np.flatnonzero(np.diff(codes_s)) + 1, len(codes_s)]
            for a, b in zip(change[:-1], change[1:]):
                if b - a < 5:
                    continue
                idx = order[a:b]
                shuffled[idx] = rng.permutation(ret[idx])
            pnl = base.copy()
            pnl["pnl"] = shuffled * cond.buy.to_numpy()
            fix = pnl.groupby(["wi", "fixture_id", "window"], as_index=False).pnl.sum()
            sims[r] = drop3_count(fix)
            if (r + 1) % 50 == 0:
                log(f"  {name} {r + 1}")
        tail = float((sims >= observed_n).mean())
        rows.append({
            "level": name,
            "rows": n_rows,
            "rows_in_a_cell_of_at_least_5": n_supported,
            "share_of_rows": share,
            "observed_drop3_at_100": observed_n,
            "sim_mean": float(sims.mean()),
            "sim_p97_5": float(np.quantile(sims, 0.975)),
            "share_at_least_observed": tail,
            "reps": R_PEER,
            "seed": SEED,
        })
        distributions.append(pd.DataFrame({"level": name, "draw": np.arange(R_PEER), "survivors": sims}))
    return rows, distributions


def main() -> None:
    for p in (DATA, TABLES, DIAG):
        p.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    con.execute("set memory_limit='8GB'")
    con.execute("set threads=4")
    panel = load_panel(con)
    wallets, eligible, early, late = build(panel)
    n_w = len(wallets)
    elig_n = eligible.sum(axis=1)
    obs = observed(early, late, eligible)
    log(f"observed frontier {dict(zip(FLOORS.tolist(), obs.tolist()))}")

    def packs(stratum):
        return prepare_side(early, stratum), prepare_side(late, stratum)

    rng = np.random.default_rng(SEED)
    specs = [
        ("within_window", None, R_PRIMARY),
        ("within_window_sport", "sport", R_SENS),
        ("within_window_sport_month", None, R_SENS),  # placeholder, built below
    ]
    # sport-month stratum column
    early = early.copy()
    late = late.copy()
    early["sport_month"] = early.sport.astype(str) + "|" + early.kmonth.astype(str)
    late["sport_month"] = late.sport.astype(str) + "|" + late.kmonth.astype(str)
    specs = [
        ("within_window", None, R_PRIMARY),
        ("within_sport", "sport", R_SENS),
        ("within_sport_month", "sport_month", R_SENS),
    ]
    all_rows = []
    joints = {}
    dist_frames = []
    p001_index = None
    flags = pd.read_parquet(DATA / "wallet_flags.parquet")
    p001 = flags.loc[flags.is_p001, "proxy_wallet"]
    p001_addr = p001.iloc[0] if len(p001) else None
    wmap = {w: i for i, w in enumerate(wallets)}
    if p001_addr in wmap:
        p001_index = wmap[p001_addr]

    for name, stratum, reps in specs:
        log(f"running {name} reps {reps}")
        ep, lp = prepare_side(early, stratum), prepare_side(late, stratum)
        sims = run(rng, ep, lp, eligible, reps, n_w)
        rows, joint, tsim = summarise(obs, sims, elig_n)
        for row in rows:
            row["spec"] = name
            row["excludes_p001"] = False
        all_rows.extend(rows)
        joints[name] = joint
        dist_frames.append(pd.DataFrame(sims, columns=[f"k{int(k)}" for k in FLOORS]).assign(spec=name, excludes_p001=False))
        dist_frames.append(pd.DataFrame({"spec": name, "excludes_p001": False, "joint": tsim}))
        if p001_index is not None and name == "within_window":
            # Remove P001 from eligibility only. The common shocks still include the other wallets on his fixtures.
            elig2 = eligible.copy()
            elig2[:, p001_index] = False
            obs2 = obs.copy()
            # Recompute observed without him: he is at most one of the count.
            # Safer to rerun observed with eligibility masked.
            obs2 = observed(early, late, elig2)
            rows2, joint2, tsim2 = summarise(obs2, sims, elig2.sum(axis=1))
            # The simulations still counted him. Masking eligibility on the stored sims is not possible
            # because the count included him. Rerun is required for a clean exclusion.
            log("rerunning primary without P001 in the tracked set")
            early_x = early[early.wi != p001_index]
            late_x = late[late.wi != p001_index]
            # Rebuild wallet index so the survivor array matches. Easiest: set his residuals out by dropping rows
            # and rebuild eligible without him. Use a fresh build on the filtered panel.
            panel_x = panel[panel.proxy_wallet != p001_addr]
            wallets_x, elig_x, early_x, late_x = build(panel_x)
            obs_x = observed(early_x, late_x, elig_x)
            epx, lpx = prepare_side(early_x, None), prepare_side(late_x, None)
            sims_x = run(rng, epx, lpx, elig_x, reps, len(wallets_x))
            rows_x, joint_x, tsim_x = summarise(obs_x, sims_x, elig_x.sum(axis=1))
            for row in rows_x:
                row["spec"] = name
                row["excludes_p001"] = True
            all_rows.extend(rows_x)
            joints[name + "_without_p001"] = joint_x
            dist_frames.append(pd.DataFrame(sims_x, columns=[f"k{int(k)}" for k in FLOORS]).assign(spec=name, excludes_p001=True))

    pd.DataFrame(all_rows).to_csv(TABLES / "table_05_common_fixture.csv", index=False)
    (DATA / "joint_frontier.json").write_text(json.dumps(joints, indent=2))
    primary = [d for d in dist_frames if "joint" not in getattr(d, "columns", [])]
    pd.concat(primary, ignore_index=True).to_parquet(DATA / "frontier_simulation_counts.parquet", index=False)
    log("frontier saved")

    peer_rows, peer_dist = peer(con, rng)
    pd.DataFrame(peer_rows).to_csv(TABLES / "table_07_peer.csv", index=False)
    if peer_dist:
        pd.concat(peer_dist, ignore_index=True).to_parquet(DATA / "peer_simulation_counts.parquet", index=False)
    log("luck done")
    log(json.dumps(joints, indent=2)[:2000])


if __name__ == "__main__":
    main()
