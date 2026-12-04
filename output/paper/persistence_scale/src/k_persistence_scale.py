"""Profitability across activity, scale and specialisation.

Uses the corrected population tables. Screens that predict a later window
are defined only on earlier fixtures. P1–P5 are reported as benchmarks.
No new winner set is chosen from the later window.
"""

from __future__ import annotations

import json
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
OUT = ROOT / "output" / "paper" / "persistence_scale"
DATA = OUT / "data"
FIG = OUT / "figures"
FX = ROOT / "output" / "tables_v2" / "population_wallet_fixture.parquet"
WC = ROOT / "output" / "tables_v2" / "population_wallet_condition.parquet"
SM = ROOT / "output" / "tables_v2" / "population_wallet_summary.parquet"
SEED = 20261103
R = 400

SCALE = [0, 1_000, 10_000, 100_000, 1_000_000, np.inf]
SCALE_LABS = ["under $1k", "$1k to $10k", "$10k to $100k", "$100k to $1m", "$1m and above"]
KS = [1, 5, 10, 20, 30, 50, 75, 100, 150, 200]


def log(msg: str) -> None:
    print(msg, flush=True)


def connect() -> duckdb.DuckDBPyConnection:
    con = duckdb.connect()
    con.execute("set memory_limit='10GB'")
    con.execute("set threads=4")
    con.execute(f"set temp_directory='{(OUT / 'tmp').as_posix()}'")
    return con


def build_wallets(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    log("wallet windows")
    con.execute(f"""
        create or replace table fx as
        select proxy_wallet, fixture_id, sport, kickoff_month,
               resolved_pnl, buy_notional, maker_buy_notional, pre_buy_notional,
               case
                 when kickoff_month between '2026-01' and '2026-05' then 'early'
                 when kickoff_month between '2026-06' and '2026-07' then 'middle'
                 when kickoff_month between '2026-08' and '2026-10' then 'late'
               end win
        from '{FX}'
        where kickoff_month between '2026-01' and '2026-10'
    """)
    con.execute("""
        create or replace table win_base as
        select proxy_wallet, win,
               count(*) fixtures,
               count(distinct sport) sports,
               sum(buy_notional) buy,
               sum(case when resolved_pnl is not null then buy_notional else 0 end) buy_resolved,
               sum(resolved_pnl) pnl,
               sum(maker_buy_notional) maker_buy,
               sum(pre_buy_notional) pre_buy,
               sum(case when resolved_pnl > 0 then 1 else 0 end) pos_fixtures
        from fx
        where win is not null
        group by 1, 2
    """)
    con.execute("""
        create or replace table win_drop as
        with ranked as (
          select proxy_wallet, win, resolved_pnl,
                 row_number() over (
                   partition by proxy_wallet, win
                   order by resolved_pnl desc nulls last
                 ) rn
          from fx
          where win is not null and resolved_pnl is not null
        )
        select proxy_wallet, win,
               sum(case when rn > 3 then resolved_pnl else 0 end) drop3,
               sum(resolved_pnl) pnl_ranked
        from ranked
        group by 1, 2
    """)
    con.execute("""
        create or replace table win_hhi as
        with b as (
          select proxy_wallet, win, buy_notional,
                 sum(buy_notional) over (partition by proxy_wallet, win) tot
          from fx
          where win is not null
        )
        select proxy_wallet, win,
               sum(power(buy_notional / nullif(tot, 0), 2)) buy_hhi
        from b
        group by 1, 2
    """)
    con.execute("""
        create or replace table win_top3 as
        with pos as (
          select proxy_wallet, win, resolved_pnl,
                 row_number() over (
                   partition by proxy_wallet, win order by resolved_pnl desc
                 ) rn,
                 sum(resolved_pnl) over (partition by proxy_wallet, win) pos_sum
          from fx
          where win is not null and resolved_pnl > 0
        )
        select proxy_wallet, win,
               sum(case when rn <= 3 then resolved_pnl else 0 end)
                 / nullif(max(pos_sum), 0) top3_pos_share,
               max(pos_sum) pos_pnl
        from pos
        group by 1, 2
    """)
    con.execute(f"""
        create or replace table fam as
        with c as (
          select proxy_wallet, family, buy_notional,
                 case
                   when strftime(to_timestamp(kickoff), '%Y-%m') between '2026-01' and '2026-05' then 'early'
                   when strftime(to_timestamp(kickoff), '%Y-%m') between '2026-06' and '2026-07' then 'middle'
                   when strftime(to_timestamp(kickoff), '%Y-%m') between '2026-08' and '2026-10' then 'late'
                 end win
          from '{WC}'
          where kickoff is not null
        ),
        g as (
          select proxy_wallet, win, family, sum(buy_notional) buy
          from c
          where win is not null
          group by 1, 2, 3
        ),
        t as (
          select proxy_wallet, win, family, buy,
                 sum(buy) over (partition by proxy_wallet, win) tot,
                 row_number() over (partition by proxy_wallet, win order by buy desc) rn
          from g
        )
        select proxy_wallet, win,
               count(*) families,
               max(case when rn = 1 then buy / nullif(tot, 0) end) top_family_share,
               sum(power(buy / nullif(tot, 0), 2)) family_hhi
        from t
        group by 1, 2
    """)
    log("joining windows")
    wide = con.execute(f"""
        with j as (
          select b.proxy_wallet, b.win, b.fixtures, b.sports, b.buy, b.buy_resolved, b.pnl,
                 b.maker_buy, b.pre_buy, b.pos_fixtures,
                 d.drop3, h.buy_hhi, t.top3_pos_share, t.pos_pnl,
                 f.families, f.top_family_share, f.family_hhi
          from win_base b
          left join win_drop d using (proxy_wallet, win)
          left join win_hhi h using (proxy_wallet, win)
          left join win_top3 t using (proxy_wallet, win)
          left join fam f using (proxy_wallet, win)
        )
        select s.proxy_wallet,
               s.buy_notional season_buy,
               s.pnl season_pnl,
               s.pnl_per_buy season_pnl_per_buy,
               s.fixtures season_fixtures,
               s.maker_buy_share season_maker,
               s.pre_match_buy_share season_pre,
               max(case when j.win = 'early' then j.fixtures end) early_fixtures,
               max(case when j.win = 'middle' then j.fixtures end) middle_fixtures,
               max(case when j.win = 'late' then j.fixtures end) late_fixtures,
               max(case when j.win = 'early' then j.buy end) early_buy,
               max(case when j.win = 'middle' then j.buy end) middle_buy,
               max(case when j.win = 'late' then j.buy end) late_buy,
               max(case when j.win = 'early' then j.buy_resolved end) early_buy_resolved,
               max(case when j.win = 'middle' then j.buy_resolved end) middle_buy_resolved,
               max(case when j.win = 'late' then j.buy_resolved end) late_buy_resolved,
               max(case when j.win = 'early' then j.pnl end) early_pnl,
               max(case when j.win = 'middle' then j.pnl end) middle_pnl,
               max(case when j.win = 'late' then j.pnl end) late_pnl,
               max(case when j.win = 'early' then j.drop3 end) early_drop3,
               max(case when j.win = 'middle' then j.drop3 end) middle_drop3,
               max(case when j.win = 'late' then j.drop3 end) late_drop3,
               max(case when j.win = 'early' then j.sports end) early_sports,
               max(case when j.win = 'late' then j.sports end) late_sports,
               max(case when j.win = 'early' then j.maker_buy / nullif(j.buy, 0) end) early_maker,
               max(case when j.win = 'late' then j.maker_buy / nullif(j.buy, 0) end) late_maker,
               max(case when j.win = 'early' then j.pre_buy / nullif(j.buy, 0) end) early_pre,
               max(case when j.win = 'late' then j.pre_buy / nullif(j.buy, 0) end) late_pre,
               max(case when j.win = 'early' then j.families end) early_families,
               max(case when j.win = 'early' then j.top_family_share end) early_top_family,
               max(case when j.win = 'early' then j.family_hhi end) early_family_hhi,
               max(case when j.win = 'early' then j.buy_hhi end) early_buy_hhi,
               max(case when j.win = 'early' then j.top3_pos_share end) early_top3_pos,
               max(case when j.win = 'early' then j.pos_fixtures end) early_pos_fixtures,
               max(case when j.win = 'late' then j.pos_fixtures end) late_pos_fixtures,
               max(case when j.win = 'early' then j.pos_pnl end) early_pos_pnl,
               max(case when j.win = 'late' then j.buy_hhi end) late_buy_hhi
        from '{SM}' s
        left join j on s.proxy_wallet = j.proxy_wallet
        group by 1, 2, 3, 4, 5, 6, 7
    """).fetchdf()
    wide.to_parquet(DATA / "k_wallets.parquet", index=False)
    log(f"wallets {len(wide)}")
    return wide


def nz(s: pd.Series) -> pd.Series:
    return s.fillna(0)


def pack_active(frame: pd.DataFrame) -> dict:
    if len(frame) == 0:
        return {"wallets": 0, "buy": 0.0, "pnl": 0.0, "bp": None, "fraction_positive": None,
                "median_pnl": None, "median_bp": None}
    pnl = frame["pnl"].to_numpy(dtype=float)
    buy = frame["buy"].to_numpy(dtype=float)
    ok = np.isfinite(pnl) & np.isfinite(buy)
    pnl, buy = pnl[ok], buy[ok]
    if len(pnl) == 0 or buy.sum() == 0:
        return {"wallets": int(len(pnl)), "buy": float(buy.sum()) if len(buy) else 0.0, "pnl": 0.0,
                "bp": None, "fraction_positive": None, "median_pnl": None, "median_bp": None}
    ratio = np.divide(pnl, buy, out=np.full(len(pnl), np.nan), where=buy > 0)
    return {
        "wallets": int(len(pnl)),
        "buy": float(buy.sum()),
        "pnl": float(pnl.sum()),
        "bp": float(pnl.sum() / buy.sum() * 1e4),
        "fraction_positive": float((pnl > 0).mean()),
        "median_pnl": float(np.median(pnl)),
        "median_bp": float(np.nanmedian(ratio) * 1e4),
    }


def boot(pnl: np.ndarray, buy: np.ndarray) -> dict:
    rng = np.random.default_rng(SEED)
    n = len(pnl)
    if n == 0 or buy.sum() == 0:
        return {"bp": None, "fraction_positive": None}
    bps = np.empty(R)
    frs = np.empty(R)
    for i in range(R):
        s = rng.integers(0, n, n)
        b = buy[s].sum()
        bps[i] = pnl[s].sum() / b * 1e4 if b else np.nan
        frs[i] = (pnl[s] > 0).mean()
    def ci(a):
        a = a[np.isfinite(a)]
        return [float(np.quantile(a, 0.025)), float(np.quantile(a, 0.975))]
    return {"bp_ci": ci(bps), "fraction_positive_ci": ci(frs), "resamples": R,
            "interval": "wallet resampling; fixtures are not reshuffled"}


def scale_label(buy: pd.Series) -> pd.Series:
    return pd.cut(buy.fillna(0), SCALE, labels=SCALE_LABS, right=False)


def eligibility(w: pd.DataFrame) -> dict:
    e_fix = nz(w.early_fixtures)
    l_fix = nz(w.late_fixtures)
    e_pnl = w.early_pnl
    l_pnl = w.late_pnl
    rows = []
    for k in [1, 10, 20, 50, 100, 200]:
        early_on = e_fix >= k
        late_on = l_fix >= k
        both = early_on & late_on
        early_only = early_on & ~late_on
        late_only = late_on & ~early_on
        ep = both & (e_pnl > 0) & (l_pnl > 0)
        eloss = both & (e_pnl <= 0) & (l_pnl <= 0)
        reverse = both & (e_pnl > 0) & (l_pnl <= 0)
        recover = both & (e_pnl <= 0) & (l_pnl > 0)
        d3 = both & (w.early_drop3 > 0) & (w.late_drop3 > 0)
        rows.append({
            "min_fixtures_each_active_window": k,
            "early_only": int(early_only.sum()),
            "early_only_profit": int((early_only & (e_pnl > 0)).sum()),
            "early_only_loss_or_flat": int((early_only & (e_pnl <= 0)).sum()),
            "late_only": int(late_only.sum()),
            "late_only_profit": int((late_only & (l_pnl > 0)).sum()),
            "late_only_loss_or_flat": int((late_only & (l_pnl <= 0)).sum()),
            "active_both": int(both.sum()),
            "both_raw_positive": int(ep.sum()),
            "both_raw_loss": int(eloss.sum()),
            "early_profit_late_loss": int(reverse.sum()),
            "early_loss_late_profit": int(recover.sum()),
            "both_drop3_positive": int(d3.sum()),
            "both_raw_positive_buy": float(w.loc[ep, "season_buy"].sum()),
            "both_raw_positive_median_season_buy": float(w.loc[ep, "season_buy"].median()) if ep.any() else None,
        })
    benchmarks = {
        "P1_raw_10": int(((e_fix >= 10) & (l_fix >= 10) & (e_pnl > 0) & (l_pnl > 0)).sum()),
        "P2_raw_20": int(((e_fix >= 20) & (l_fix >= 20) & (e_pnl > 0) & (l_pnl > 0)).sum()),
        "P3_raw_50": int(((e_fix >= 50) & (l_fix >= 50) & (e_pnl > 0) & (l_pnl > 0)).sum()),
        "P4_drop3_50": int(((e_fix >= 50) & (l_fix >= 50) & (w.early_drop3 > 0) & (w.late_drop3 > 0)).sum()),
        "P5_drop3_100": int(((e_fix >= 100) & (l_fix >= 100) & (w.early_drop3 > 0) & (w.late_drop3 > 0)).sum()),
    }
    season = {
        "wallets": int(len(w)),
        "any_positive_season_pnl": int((w.season_pnl > 0).sum()),
        "season_loss_or_flat": int((w.season_pnl <= 0).sum()),
        "no_early_and_no_late": int(((e_fix == 0) & (l_fix == 0)).sum()),
    }
    return {"by_threshold": rows, "benchmarks_P1_to_P5": benchmarks, "season": season}


def frontier(w: pd.DataFrame) -> list:
    e_fix = nz(w.early_fixtures)
    l_fix = nz(w.late_fixtures)
    out = []
    for k in KS:
        both = (e_fix >= k) & (l_fix >= k)
        raw = both & (w.early_pnl > 0) & (w.late_pnl > 0)
        d3 = both & (w.early_drop3 > 0) & (w.late_drop3 > 0)
        out.append({
            "min_fixtures_each_window": k,
            "active_both": int(both.sum()),
            "raw_both_positive": int(raw.sum()),
            "drop3_both_positive": int(d3.sum()),
            "raw_positive_season_buy": float(w.loc[raw, "season_buy"].sum()),
            "raw_positive_median_season_buy": float(w.loc[raw, "season_buy"].median()) if raw.any() else None,
            "drop3_positive_median_season_buy": float(w.loc[d3, "season_buy"].median()) if d3.any() else None,
        })
    return out


def harshness(w: pd.DataFrame) -> list:
    """Early window only. Drop-three removes the three best fixture results."""
    d = w[nz(w.early_fixtures) >= 1].copy()
    d["n"] = d.early_fixtures
    d["removed"] = np.where(d.early_pnl > 0, 1 - d.early_drop3 / d.early_pnl, np.nan)
    d["excess_top3"] = d.early_top3_pos - np.minimum(3, d.early_pos_fixtures) / d.early_pos_fixtures.replace(0, np.nan)
    bins = [1, 4, 11, 21, 51, 101, 10_000]
    labs = ["1 to 3", "4 to 10", "11 to 20", "21 to 50", "51 to 100", "101 and above"]
    d["bin"] = pd.cut(d.n, bins, right=False, labels=labs)
    d["focus"] = np.where(d.early_sports >= 3, "three or more competitions",
                          np.where(d.early_sports == 1, "one competition", "two competitions"))
    rows = []
    for (b, f), g in d.groupby(["bin", "focus"], observed=True):
        raw = g.early_pnl > 0
        rows.append({
            "early_fixtures": str(b),
            "competitions": f,
            "wallets": int(len(g)),
            "raw_positive": int(raw.sum()),
            "drop3_positive": int((g.early_drop3 > 0).sum()),
            "raw_positive_and_drop3_positive": int((raw & (g.early_drop3 > 0)).sum()),
            "median_share_of_profit_removed_by_drop3": float(g.loc[raw, "removed"].median()) if raw.any() else None,
            "median_top3_share_of_positive_fixture_pnl": float(g.loc[raw, "early_top3_pos"].median()) if raw.any() else None,
            "median_top3_share_minus_3_over_n": float(g.loc[raw, "excess_top3"].median()) if raw.any() else None,
        })
    return rows


def distributions(w: pd.DataFrame) -> list:
    d = w[(nz(w.early_fixtures) >= 10) & (nz(w.late_fixtures) >= 10)].copy()
    d["scale"] = scale_label(d.season_buy)
    rows = []
    for lab, g in d.groupby("scale", observed=True):
        pnl = g.season_pnl.to_numpy()
        buy = g.season_buy.to_numpy()
        ratio = np.divide(pnl, buy, out=np.full(len(pnl), np.nan), where=buy > 0)
        pos = pnl[pnl > 0].sum()
        neg = pnl[pnl < 0].sum()
        rows.append({
            "season_purchase_bin": str(lab),
            "wallets_active_both_windows_at_least_10": int(len(g)),
            "fraction_positive_season_pnl": float((pnl > 0).mean()),
            "total_pnl": float(pnl.sum()),
            "total_buy": float(buy.sum()),
            "pnl_per_purchase_dollar_bp": float(pnl.sum() / buy.sum() * 1e4) if buy.sum() else None,
            "median_pnl": float(np.median(pnl)),
            "p10_pnl": float(np.quantile(pnl, 0.10)),
            "p90_pnl": float(np.quantile(pnl, 0.90)),
            "median_bp": float(np.nanmedian(ratio) * 1e4),
            "p10_bp": float(np.nanquantile(ratio, 0.10) * 1e4),
            "p90_bp": float(np.nanquantile(ratio, 0.90) * 1e4),
            "sum_of_positive_pnl": float(pos),
            "sum_of_negative_pnl": float(neg),
        })
    return rows


def repeated_by_scale(w: pd.DataFrame) -> list:
    """Descriptive. Uses both windows, so it is not a forecast."""
    d = w.copy()
    d["scale"] = scale_label(d.early_buy)
    rows = []
    for lab, g in d.groupby("scale", observed=True):
        for k in [1, 10, 20, 50]:
            both = (nz(g.early_fixtures) >= k) & (nz(g.late_fixtures) >= k)
            raw = both & (g.early_pnl > 0) & (g.late_pnl > 0)
            d3 = both & (g.early_drop3 > 0) & (g.late_drop3 > 0)
            one = g.early_sports == 1
            rows.append({
                "early_purchase_bin": str(lab),
                "min_fixtures_each_window": k,
                "active_both": int(both.sum()),
                "raw_both_positive": int(raw.sum()),
                "drop3_both_positive": int(d3.sum()),
                "raw_both_positive_and_one_competition": int((raw & one).sum()),
                "raw_both_positive_median_early_fixtures": float(g.loc[raw, "early_fixtures"].median()) if raw.any() else None,
            })
    return rows


def eval_screen(w: pd.DataFrame, mask: pd.Series, future: str) -> dict:
    sel = w.loc[mask]
    fix = nz(sel[f"{future}_fixtures"])
    present = sel[fix >= 1]
    pnl = present[f"{future}_pnl"].to_numpy(dtype=float)
    buy = present[f"{future}_buy_resolved"].to_numpy(dtype=float)
    unresolved_buy = float(present[f"{future}_buy"].fillna(0).sum() - np.nansum(present[f"{future}_buy_resolved"].to_numpy(dtype=float)))
    ok = np.isfinite(pnl) & np.isfinite(buy)
    out = {
        "selected": int(mask.sum()),
        "inactive_in_evaluation_window": int((fix < 1).sum()),
        "traded_but_unresolved": int((~ok).sum()),
        "unresolved_purchase_notional": unresolved_buy,
        "active": pack_active(pd.DataFrame({"pnl": pnl[ok], "buy": buy[ok]})),
    }
    out["active"].update(boot(pnl[ok], buy[ok]))
    return out


def prediction(w: pd.DataFrame) -> dict:
    e_fix = nz(w.early_fixtures)
    base10 = e_fix >= 10
    profit10 = base10 & (w.early_pnl > 0)
    screens = {
        "early_at_least_10_fixtures": base10,
        "early_profit_and_at_least_10": profit10,
        "early_profit_and_at_least_20": (e_fix >= 20) & (w.early_pnl > 0),
        "early_profit_and_at_least_50": (e_fix >= 50) & (w.early_pnl > 0),
        "early_drop3_positive_and_at_least_50": (e_fix >= 50) & (w.early_drop3 > 0),
        "early_profit_10_and_buy_under_10k": profit10 & (w.early_buy.fillna(0) < 10_000),
        "early_profit_10_and_buy_10k_to_100k": profit10 & w.early_buy.between(10_000, 100_000, inclusive="left"),
        "early_profit_10_and_buy_100k_to_1m": profit10 & w.early_buy.between(100_000, 1_000_000, inclusive="left"),
        "early_profit_10_and_buy_at_least_1m": profit10 & (w.early_buy >= 1_000_000),
        "early_profit_10_and_one_competition": profit10 & (w.early_sports == 1),
        "early_profit_10_and_three_or_more_competitions": profit10 & (w.early_sports >= 3),
        "early_profit_10_and_maker_share_at_least_0_5": profit10 & (w.early_maker >= 0.5),
        "early_profit_10_and_maker_share_below_0_2": profit10 & (w.early_maker < 0.2),
        "early_profit_10_and_prematch_at_least_0_8": profit10 & (w.early_pre >= 0.8),
        "early_profit_10_and_prematch_below_0_2": profit10 & (w.early_pre < 0.2),
        "early_profit_10_and_top_family_at_least_0_8": profit10 & (w.early_top_family >= 0.8),
    }
    out = {}
    for name, mask in screens.items():
        out[name] = {
            "june_july": eval_screen(w, mask, "middle"),
            "august_october": eval_screen(w, mask, "late"),
        }
        log(f"screen {name} late active {out[name]['august_october']['active']['wallets']}")
    return out


def specialists_excluded(w: pd.DataFrame) -> dict:
    e_fix = nz(w.early_fixtures)
    l_fix = nz(w.late_fixtures)
    one = w.early_sports == 1
    raw10 = (e_fix >= 10) & (l_fix >= 10) & (w.early_pnl > 0) & (w.late_pnl > 0)
    raw20 = (e_fix >= 20) & (l_fix >= 20) & (w.early_pnl > 0) & (w.late_pnl > 0)
    p4 = (e_fix >= 50) & (l_fix >= 50) & (w.early_drop3 > 0) & (w.late_drop3 > 0)
    p5 = (e_fix >= 100) & (l_fix >= 100) & (w.early_drop3 > 0) & (w.late_drop3 > 0)
    def block(mask):
        g = w.loc[mask]
        return {
            "wallets": int(mask.sum()),
            "one_competition": int((mask & one).sum()),
            "median_early_fixtures": float(g.early_fixtures.median()) if mask.any() else None,
            "median_season_buy": float(g.season_buy.median()) if mask.any() else None,
            "below_50_fixtures_in_either_window": int((mask & ((e_fix < 50) | (l_fix < 50))).sum()),
            "fail_drop3": int((mask & ~((w.early_drop3 > 0) & (w.late_drop3 > 0))).sum()),
        }
    return {
        "raw_positive_at_least_10_each_window": block(raw10),
        "of_which_not_in_P4": block(raw10 & ~p4),
        "of_which_not_in_P5": block(raw10 & ~p5),
        "raw_positive_at_least_20_each_window_and_one_competition": block(raw20 & one),
        "of_those_not_in_P4": block(raw20 & one & ~p4),
        "P4": block(p4),
        "P5": block(p5),
    }


def paradox(w: pd.DataFrame) -> dict:
    """May screen: early drop3 > 0 and at least 50 early fixtures. Autumn is the evaluation."""
    sel = w[(nz(w.early_fixtures) >= 50) & (w.early_drop3 > 0)].copy()
    inactive = int((nz(sel.late_fixtures) < 1).sum())
    present = sel[nz(sel.late_fixtures) >= 1].copy()
    ok = np.isfinite(present.late_pnl.to_numpy(dtype=float)) & np.isfinite(present.late_buy_resolved.to_numpy(dtype=float))
    unresolved = int((~ok).sum())
    a = present.loc[ok].copy()
    pnl = a.late_pnl.to_numpy(dtype=float)
    buy = a.late_buy_resolved.to_numpy(dtype=float)
    order = np.argsort(pnl)
    cum = np.cumsum(pnl[order])
    pos = float(pnl[pnl > 0].sum())
    neg = float(pnl[pnl < 0].sum())

    def tail(drop_n: int) -> dict:
        keep = np.ones(len(a), dtype=bool)
        keep[order[:drop_n]] = False
        return pack_active(pd.DataFrame({"pnl": pnl[keep], "buy": buy[keep]})) | {"wallets_removed": drop_n}

    a = a.assign(_pnl=pnl, _buy=buy)
    cols = ["proxy_wallet", "late_pnl", "late_buy_resolved", "early_fixtures", "early_sports", "early_maker", "early_pre", "early_buy", "late_maker", "late_pre"]
    losers = a.nsmallest(8, "late_pnl")[cols]
    winners = a.nlargest(8, "late_pnl")[cols]

    def slim(frame):
        rows = []
        for i, r in enumerate(frame.itertuples(index=False), 1):
            rows.append({
                "rank": i,
                "wallet": r.proxy_wallet[:10],
                "late_pnl": float(r.late_pnl),
                "late_buy": float(r.late_buy_resolved or 0),
                "late_bp": float(r.late_pnl / r.late_buy_resolved * 1e4) if r.late_buy_resolved else None,
                "early_fixtures": float(r.early_fixtures),
                "early_competitions": float(r.early_sports) if pd.notna(r.early_sports) else None,
                "early_maker_share": float(r.early_maker) if pd.notna(r.early_maker) else None,
                "early_prematch_share": float(r.early_pre) if pd.notna(r.early_pre) else None,
                "early_buy": float(r.early_buy or 0),
            })
        return rows

    def regime(frame, col, labs):
        out = []
        for lab, g in frame.groupby(col, observed=True):
            out.append({"bin": str(lab), **pack_active(pd.DataFrame({"pnl": g.late_pnl, "buy": g.late_buy_resolved.fillna(0)}))})
        return out

    a["maker_bin"] = pd.cut(a.early_maker, [-0.01, 0.2, 0.5, 0.8, 1.01],
                            labels=["maker under 0.2", "0.2 to 0.5", "0.5 to 0.8", "0.8 and above"])
    a["pre_bin"] = pd.cut(a.early_pre, [-0.01, 0.2, 0.8, 1.01],
                          labels=["pre-match under 0.2", "0.2 to 0.8", "0.8 and above"])
    a["sport_bin"] = np.where(a.early_sports >= 3, "three or more competitions",
                              np.where(a.early_sports == 1, "one competition", "two competitions"))
    a["scale"] = scale_label(a.early_buy)
    buy_neg = float(a.loc[a.late_pnl <= 0, "late_buy_resolved"].sum())
    return {
        "definition": "Early window January–May, at least 50 fixtures, profit after removing the three best fixture results is positive. Evaluation is August–October among wallets that traded then. Inactivity is counted separately and is not a loss.",
        "selected_in_may": int(len(sel)),
        "inactive_in_autumn": inactive,
        "traded_but_unresolved": unresolved,
        "active_autumn": pack_active(pd.DataFrame({"pnl": pnl, "buy": buy})),
        "sum_of_positive_wallet_pnl": pos,
        "sum_of_negative_wallet_pnl": neg,
        "fraction_of_autumn_purchases_in_wallets_with_nonpositive_pnl": buy_neg / float(buy.sum()) if buy.sum() else None,
        "pnl_percentiles": {k: float(np.quantile(pnl, q)) for k, q in
                            [("p10", 0.1), ("p25", 0.25), ("p50", 0.5), ("p75", 0.75), ("p90", 0.9), ("p99", 0.99)]},
        "after_removing_largest_losses": [tail(n) for n in (1, 5, 10, 25)],
        "largest_autumn_losses": slim(losers),
        "largest_autumn_gains": slim(winners),
        "by_early_purchase": regime(a, "scale", None),
        "by_early_competitions": regime(a, "sport_bin", None),
        "by_early_maker_share": regime(a, "maker_bin", None),
        "by_early_prematch_share": regime(a, "pre_bin", None),
        "cumulative_pnl_from_largest_loss": [float(x) for x in cum[:: max(1, len(cum) // 40)]],
    }


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    DATA.mkdir(parents=True, exist_ok=True)
    (OUT / "tmp").mkdir(parents=True, exist_ok=True)
    w = build_wallets(connect())
    log("tables")
    result = {
        "population_wallets": int(len(w)),
        "windows": {
            "early": "January–May 2026",
            "middle_held_out_of_P_screens": "June–July 2026",
            "late": "August–October 2026",
        },
        "capital": "Purchase notional is cumulative spending on contracts. The tape does not contain posted collateral, and the same dollars can be reused across fixtures. Purchase notional is not available capital, and profit divided by purchases is not a return on capital.",
        "eligibility": eligibility(w),
        "frontier": frontier(w),
        "drop3_harshness_in_the_early_window": harshness(w),
        "distributions_both_windows_at_least_10": distributions(w),
        "repeated_profit_by_early_scale": repeated_by_scale(w),
        "specialists_and_P4_P5": specialists_excluded(w),
        "prediction": prediction(w),
        "paradox_may_drop3_50_evaluated_in_autumn": paradox(w),
    }
    (DATA / "k_results.json").write_text(json.dumps(result, indent=2, allow_nan=False))
    log("wrote k_results.json")
    # compact check against the known P counts and the paradox
    b = result["eligibility"]["benchmarks_P1_to_P5"]
    p = result["paradox_may_drop3_50_evaluated_in_autumn"]["active_autumn"]
    print(json.dumps({"P": b, "paradox_wallets": p["wallets"], "paradox_bp": p["bp"], "paradox_frac": p["fraction_positive"]}, indent=2))


if __name__ == "__main__":
    main()
