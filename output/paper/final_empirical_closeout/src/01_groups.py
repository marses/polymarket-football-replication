"""Reproduce the frozen counts and split the 191 around the two large accounts.

P001 is the strict-screen wallet with the largest club-window profit.
L001 is the 191-wallet account with the largest season profit.
The report tables store labels and counts, not addresses.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (  # noqa: E402
    COND, DATA, DIAG, FEAT, FX, KW, MEM, REB, SM, TABLES, WCND,
)

FLOORS = [10, 20, 50, 100, 150, 200, 250, 300, 350, 400, 500]


def log(msg: str) -> None:
    print(msg, flush=True)


def bp(pnl, buy):
    return float(pnl / buy * 1e4) if buy else None


def conc(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    pos = np.sort(x[x > 0])[::-1]
    gains = float(pos.sum()) if len(pos) else 0.0

    def n_for(f):
        if gains <= 0:
            return None
        return int(np.searchsorted(np.cumsum(pos), f * gains) + 1)

    return {
        "n": int(len(x)),
        "n_positive": int((x > 0).sum()),
        "n_negative": int((x < 0).sum()),
        "sum": float(x.sum()) if len(x) else 0.0,
        "mean": float(x.mean()) if len(x) else None,
        "median": float(np.median(x)) if len(x) else None,
        "gains": gains,
        "losses": float(x[x < 0].sum()) if (x < 0).any() else 0.0,
        "top1": float(pos[:1].sum()) if len(pos) else 0.0,
        "top3": float(pos[:3].sum()) if len(pos) else 0.0,
        "top5": float(pos[:5].sum()) if len(pos) else 0.0,
        "top10": float(pos[:10].sum()) if len(pos) else 0.0,
        "wallets_for_half_of_gains": n_for(0.5),
        "wallets_for_90_of_gains": n_for(0.9),
    }


def period_block(d, p):
    pnl = d[f"{p}_pnl"].fillna(0)
    buy = d[f"{p}_buy"].fillna(0)
    out = conc(pnl)
    out["buy"] = float(buy.sum())
    out["bp"] = bp(out["sum"], out["buy"])
    return out


def main() -> None:
    for p in (DATA, TABLES, DIAG):
        p.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    con.execute("set memory_limit='6GB'")
    con.execute("set threads=4")

    ident = con.execute(f"""
        select
          (select count(*) from '{SM}') wallets,
          (select count(distinct fixture_id) from '{COND}') fixtures,
          (select count(*) from '{COND}') conditions,
          (select sum(case when status='resolved' then buy_notional end) from '{WCND}') buy_resolved,
          (select sum(case when status<>'resolved' then buy_notional end) from '{WCND}') buy_unresolved,
          (select sum(case when status='resolved' then pnl end) from '{WCND}') pnl_after,
          (select sum(case when status='resolved' then taker_fee end) from '{WCND}') fee,
          (select sum(case when status='resolved' then pnl + taker_fee end) from '{WCND}') pnl_before
    """).fetchdf().iloc[0].to_dict()
    ident = {k: (int(v) if k in ("wallets", "fixtures", "conditions") else float(v)) for k, v in ident.items()}
    ident["checks"] = {
        "wallets_438021": ident["wallets"] == 438021,
        "fixtures_1817": ident["fixtures"] == 1817,
        "pnl_after": abs(ident["pnl_after"] + 33_781_039) < 5_000,
        "fee": abs(ident["fee"] - 33_710_358) < 5_000,
        "pnl_before": abs(ident["pnl_before"] + 70_680) < 5_000,
    }
    (DATA / "population_identity.json").write_text(json.dumps(ident, indent=2))
    log(json.dumps(ident["checks"]))

    k = pd.read_parquet(KW)
    for c in k.columns:
        if c != "proxy_wallet":
            k[c] = pd.to_numeric(k[c], errors="coerce")
    mem = pd.read_parquet(MEM)
    cohorts = {name: set(mem.loc[mem.cohort == name, "proxy_wallet"]) for name in
               ("large_maker_1m_50", "robust_winner_maker", "reversing_maker", "losing_maker", "recovering_maker")}
    e, l = k.early_fixtures.fillna(0), k.late_fixtures.fillna(0)
    both10 = (e >= 10) & (l >= 10)
    large = both10 & (k.season_buy >= 1_000_000)
    p5 = (e >= 100) & (l >= 100) & (k.early_drop3 > 0) & (k.late_drop3 > 0)
    drop10 = both10 & (k.early_drop3 > 0) & (k.late_drop3 > 0)
    g10k = drop10 & (k.early_buy.fillna(0) >= 10_000)
    assert int(large.sum()) == 191
    assert int(p5.sum()) == 28
    assert int(g10k.sum()) == 91
    assert len(cohorts["robust_winner_maker"]) == 18
    assert len(cohorts["reversing_maker"]) == 38

    p5d = k.loc[p5].copy()
    p5d["club"] = p5d.early_pnl.fillna(0) + p5d.late_pnl.fillna(0)
    p001 = p5d.loc[p5d.club.idxmax(), "proxy_wallet"]
    k191 = k.loc[large].copy()
    l001 = k191.loc[k191.season_pnl.idxmax(), "proxy_wallet"]
    mapping = {
        "l001_in_191": bool(l001 in set(k191.proxy_wallet)),
        "l001_in_p5": bool(l001 in set(p5d.proxy_wallet)),
        "l001_in_maker_screen": bool(l001 in cohorts["large_maker_1m_50"]),
        "p001_in_18": bool(p001 in cohorts["robust_winner_maker"]),
    }
    (DATA / "identity_check.json").write_text(json.dumps(mapping, indent=2))
    log(json.dumps(mapping))

    ids191 = set(k191.proxy_wallet)
    other_large = cohorts["large_maker_1m_50"] - cohorts["robust_winner_maker"] - cohorts["reversing_maker"]
    groups = {
        "p001": {p001},
        "l001": {l001},
        "other_persistent_17": cohorts["robust_winner_maker"] - {p001},
        "reversing_38": cohorts["reversing_maker"],
        "other_large_29": other_large,
        "other_outside_105": (ids191 - cohorts["large_maker_1m_50"]) - {l001},
    }
    assert sum(len(v) for v in groups.values()) == 191
    assert len(set.union(*groups.values())) == 191

    # Symmetric early-only drop-three makers: the 31.
    sym = k[k.proxy_wallet.isin(cohorts["large_maker_1m_50"])].copy()
    early_only = set(sym.loc[(sym.early_drop3 > 0) & ~(sym.late_drop3 > 0), "proxy_wallet"])
    log(f"symmetric early-only drop3 makers {len(early_only)}")

    def pack(name, ids):
        d = k[k.proxy_wallet.isin(ids)]
        row = {"group": name, "n": int(len(d))}
        for p in ("early", "middle", "late"):
            b = period_block(d, p)
            for key, val in b.items():
                row[f"{p}_{key}"] = val
        row["season_pnl"] = float(d.season_pnl.fillna(0).sum())
        row["season_buy"] = float(d.season_buy.fillna(0).sum())
        row["season_bp"] = bp(row["season_pnl"], row["season_buy"])
        row["club_pnl"] = float((d.early_pnl.fillna(0) + d.late_pnl.fillna(0)).sum())
        row["three_pnl"] = row["club_pnl"] + float(d.middle_pnl.fillna(0).sum())
        sell = con.execute(f"""
            select coalesce(sum(sell_notional),0)
            from '{SM}' where proxy_wallet in ({",".join("'"+w+"'" for w in ids)})
        """).fetchone()[0] if ids else 0
        row["season_sell"] = float(sell)
        return row

    order = ["p001", "l001", "other_persistent_17", "reversing_38", "other_large_29", "other_outside_105", "all_191"]
    groups["all_191"] = ids191
    rows = [pack(name, groups[name]) for name in order]
    # Two-account residual.
    rest = ids191 - {p001, l001}
    rows.append(pack("other_189", rest))
    two = pack("p001_plus_l001", {p001, l001})
    rows.append(two)
    pd.DataFrame(rows).to_csv(TABLES / "table_01_two_accounts.csv", index=False)
    log(f"two accounts {two['season_pnl']:.0f} other 189 {rows[-2]['season_pnl']:.0f}")

    # 28 decomposition.
    p5_rows = []
    for name, ids in (
        ("all_28", set(p5d.proxy_wallet)),
        ("p001", {p001}),
        ("other_27", set(p5d.proxy_wallet) - {p001}),
        ("p002_and_rest", None),
    ):
        if name != "p002_and_rest":
            p5_rows.append(pack(name, ids))
    other = k[k.proxy_wallet.isin(set(p5d.proxy_wallet) - {p001})].copy()
    other["club"] = other.early_pnl.fillna(0) + other.late_pnl.fillna(0)
    p002 = other.loc[other.club.idxmax(), "proxy_wallet"]
    p5_rows.append(pack("p002", {p002}))
    p5_rows.append(pack("remaining_26", set(other.proxy_wallet) - {p002}))
    o = other
    detail = {
        "positive_all_three": int(((o.early_pnl > 0) & (o.middle_pnl > 0) & (o.late_pnl > 0)).sum()),
        "positive_both_clubs_wc_loss": int(((o.early_pnl > 0) & (o.late_pnl > 0) & ~(o.middle_pnl > 0)).sum()),
        "p002_club": float(other.loc[other.proxy_wallet == p002, "club"].iloc[0]),
        "p002_wc": float(other.loc[other.proxy_wallet == p002, "middle_pnl"].iloc[0]),
        "rank_note": "Rank correlation inside this group is not used as evidence of skill. The group was selected on the two club windows.",
    }
    # How many of the 27 fail drop-three if their single best fixture, rather than three, is the story:
    # count wallets whose drop3 is positive but raw profit is less than twice the top fixture. Approximate with early_pnl - early_drop3 (the top three).
    detail["other_27_whose_top3_exceed_half_of_club_profit"] = None
    (DATA / "p5_detail.json").write_text(json.dumps(detail, indent=2))
    pd.DataFrame(p5_rows).to_csv(TABLES / "table_02_p5.csv", index=False)

    # 91 distribution.
    g = k.loc[g10k].copy()
    g["club"] = g.early_pnl.fillna(0) + g.late_pnl.fillna(0)
    ex = g[g.proxy_wallet != p001]
    dist = {
        "n": int(len(g)),
        "club": float(g.club.sum()),
        "club_without_p001": float(ex.club.sum()),
        "median": float(g.club.median()),
        "over_100": int((g.club > 100).sum()),
        "over_1000": int((g.club > 1000).sum()),
        "over_10000": int((g.club > 10_000).sum()),
        "over_100000": int((g.club > 100_000).sum()),
        "wc_positive": int((g.middle_pnl > 0).sum()),
        "wc_positive_without_p001": int((ex.middle_pnl > 0).sum()),
    }
    c = conc(g.club)
    dist.update({f"club_{k}": v for k, v in c.items() if k in ("top1", "top3", "top5", "top10", "wallets_for_half_of_gains")})
    (DATA / "group_91.json").write_text(json.dumps(dist, indent=2))

    # Frontier.
    front = []
    for kmin in FLOORS:
        both = (e >= kmin) & (l >= kmin)
        raw = both & (k.early_pnl > 0) & (k.late_pnl > 0)
        drop = both & (k.early_drop3 > 0) & (k.late_drop3 > 0)
        for label, mask in (("all", drop), ("without_p001", drop & (k.proxy_wallet != p001))):
            sub = k.loc[mask]
            club = sub.early_pnl.fillna(0) + sub.late_pnl.fillna(0)
            buy = sub.early_buy.fillna(0) + sub.late_buy.fillna(0)
            cc = conc(club)
            front.append({
                "min_fixtures": kmin,
                "slice": label,
                "eligible": int((both if label == "all" else both & (k.proxy_wallet != p001)).sum()),
                "raw_both_positive": int((raw if label == "all" else raw & (k.proxy_wallet != p001)).sum()),
                "drop3": int(len(sub)),
                "early_pnl": float(sub.early_pnl.fillna(0).sum()),
                "late_pnl": float(sub.late_pnl.fillna(0).sum()),
                "club_pnl": float(club.sum()),
                "club_buy": float(buy.sum()),
                "club_bp": bp(float(club.sum()), float(buy.sum())),
                "top1_share_of_club_gains": (cc["top1"] / cc["gains"]) if cc["gains"] else None,
                "wallets_for_half_of_gains": cc["wallets_for_half_of_gains"],
            })
    pd.DataFrame(front).to_csv(TABLES / "table_04_frontier.csv", index=False)

    # Prospective 64.
    mfix = k.middle_fixtures.fillna(0)
    screen = (e >= 50) & (mfix >= 50) & (k.early_drop3 > 0) & (k.middle_drop3 > 0)
    def screen_row(mask, name):
        d = k.loc[mask]
        return {
            "screen": name, "n": int(len(d)),
            "late_pnl": float(d.late_pnl.fillna(0).sum()),
            "late_buy": float(d.late_buy.fillna(0).sum()),
            "late_bp": bp(float(d.late_pnl.fillna(0).sum()), float(d.late_buy.fillna(0).sum())),
            "late_positive": int((d.late_pnl > 0).sum()),
            "late_median": float(d.late_pnl.median()) if len(d) else None,
            "middle_pnl": float(d.middle_pnl.fillna(0).sum()),
            "middle_buy": float(d.middle_buy.fillna(0).sum()),
        }
    pd.DataFrame([
        screen_row(screen, "prospective_64"),
        screen_row(screen & (k.proxy_wallet != p001), "without_p001"),
    ]).to_csv(TABLES / "table_prospective_64.csv", index=False)

    # Behaviour for 18 and the symmetric 31.
    sm = pd.read_parquet(SM, columns=["proxy_wallet", "vwap_entry", "sell_share_of_buys", "maker_buy_share", "pre_match_buy_share", "buy_ge_90", "buy_notional"])
    feat = pd.read_parquet(FEAT, columns=["proxy_wallet", "frac_conditions_both_sides"])
    beh = k[["proxy_wallet", "season_buy", "season_pnl", "early_pnl", "middle_pnl", "late_pnl",
             "early_buy", "middle_buy", "late_buy", "season_maker", "season_pre"]].merge(sm, on="proxy_wallet", how="left").merge(feat, on="proxy_wallet", how="left")
    beh["high_price_share"] = beh.buy_ge_90 / beh.buy_notional.replace(0, np.nan)
    beh["slice"] = np.where(beh.proxy_wallet.isin(cohorts["robust_winner_maker"]), "drop3_both_18",
                    np.where(beh.proxy_wallet.isin(early_only), "drop3_early_only", ""))
    sub = beh[beh.slice != ""]
    dist_rows = []
    for sl, gbeh in sub.groupby("slice"):
        for col in ("season_maker", "season_pre", "vwap_entry", "sell_share_of_buys", "high_price_share", "frac_conditions_both_sides"):
            s = gbeh[col].dropna()
            qs = s.quantile([0.25, 0.5, 0.75])
            dist_rows.append({"slice": sl, "variable": col, "n": int(len(s)),
                              "p25": float(qs.loc[0.25]), "p50": float(qs.loc[0.5]), "p75": float(qs.loc[0.75])})
    pd.DataFrame(dist_rows).to_csv(TABLES / "table_12_symmetric_behaviour.csv", index=False)
    sym_pnl = []
    for sl, ids in (("drop3_both_18", cohorts["robust_winner_maker"]), ("drop3_early_only", early_only)):
        sym_pnl.append(pack(sl, ids))
    pd.DataFrame(sym_pnl).to_csv(TABLES / "table_12_symmetric_pnl.csv", index=False)

    # August 1–October 23 window, our tape, for the external comparison.
    win = con.execute(f"""
        select sport,
               count(distinct fixture_id) fixtures,
               count(distinct proxy_wallet) wallets,
               sum(buy_notional) buy,
               sum(sell_notional) sell,
               sum(resolved_pnl) pnl,
               sum(fills) fills
        from '{FX}'
        where kickoff >= epoch(timestamp '2026-08-01')
          and kickoff < epoch(timestamp '2026-10-24')
        group by 1
        order by buy desc
    """).fetchdf()
    win.to_csv(TABLES / "table_13_our_window_by_sport.csv", index=False)
    wallets_win = con.execute(f"""
        with w as (
          select proxy_wallet,
                 sum(buy_notional) buy,
                 sum(fills) fills,
                 sum(resolved_pnl) pnl
          from '{FX}'
          where kickoff >= epoch(timestamp '2026-08-01')
            and kickoff < epoch(timestamp '2026-10-24')
          group by 1
        )
        select
          count(*) wallets,
          count(*) filter (where fills >= 5) fills_ge_5,
          count(*) filter (where fills >= 10) fills_ge_10,
          count(*) filter (where buy >= 10000) buy_ge_10k,
          count(*) filter (where buy >= 1000000) buy_ge_1m,
          sum(buy) buy, sum(pnl) pnl
        from w
    """).fetchdf().iloc[0].to_dict()
    (DATA / "copygrade_window_ours.json").write_text(json.dumps({k: (int(v) if k != "buy" and k != "pnl" else float(v)) for k, v in wallets_win.items()}, indent=2))

    # Schedule-based rebate model M, already computed in the v2 calibration. Not an observed payment.
    reb = con.execute(f"""
        select proxy_wallet, sum(reb_m) reb_m, sum(reb_md) reb_md, sum(reb_t) reb_t
        from '{REB}'
        group by 1
    """).fetchdf()
    reb.to_parquet(DATA / "rebate_by_wallet.parquet", index=False)
    target_sets = {
        "p001": {p001}, "l001": {l001},
        "other_27": set(p5d.proxy_wallet) - {p001},
        "persistent_18": cohorts["robust_winner_maker"],
        "reversing_38": cohorts["reversing_maker"],
        "all_191": ids191,
    }
    reb_rows = []
    for name, ids in target_sets.items():
        sub = reb[reb.proxy_wallet.isin(ids)]
        reb_rows.append({"group": name, "wallets_with_a_model_row": int(sub.proxy_wallet.nunique()),
                         "model_M": float(sub.reb_m.sum()), "model_Md": float(sub.reb_md.sum()), "model_T": float(sub.reb_t.sum())})
    total_pool = float(reb.reb_m.sum())
    reb_rows.append({"group": "all_wallets_in_model", "wallets_with_a_model_row": int(reb.proxy_wallet.nunique()),
                     "model_M": total_pool, "model_Md": float(reb.reb_md.sum()), "model_T": float(reb.reb_t.sum())})
    pd.DataFrame(reb_rows).to_csv(TABLES / "table_11_rebate_model.csv", index=False)

    # Wallet list for the capital extract.
    ids_cap = ids191 | set(p5d.proxy_wallet) | set(g.proxy_wallet) | early_only
    pd.DataFrame({"proxy_wallet": sorted(ids_cap)}).to_parquet(DATA / "capital_wallets.parquet", index=False)
    flags = pd.DataFrame({"proxy_wallet": sorted(ids_cap)})
    flags["is_p001"] = flags.proxy_wallet == p001
    flags["is_l001"] = flags.proxy_wallet == l001
    flags["is_p002"] = flags.proxy_wallet == p002
    flags["is_p5"] = flags.proxy_wallet.isin(set(p5d.proxy_wallet))
    flags["is_191"] = flags.proxy_wallet.isin(ids191)
    flags["is_91"] = flags.proxy_wallet.isin(set(g.proxy_wallet))
    flags["is_18"] = flags.proxy_wallet.isin(cohorts["robust_winner_maker"])
    flags["is_38"] = flags.proxy_wallet.isin(cohorts["reversing_maker"])
    flags["is_29"] = flags.proxy_wallet.isin(other_large)
    flags["is_31"] = flags.proxy_wallet.isin(early_only)
    flags["group191"] = np.where(flags.is_p001, "p001",
                          np.where(flags.is_l001, "l001",
                          np.where(flags.proxy_wallet.isin(groups["other_persistent_17"]), "other_persistent_17",
                          np.where(flags.is_38, "reversing_38",
                          np.where(flags.is_29, "other_large_29",
                          np.where(flags.proxy_wallet.isin(groups["other_outside_105"]), "other_outside_105", ""))))))
    flags.to_parquet(DATA / "wallet_flags.parquet", index=False)
    log(f"capital wallets {len(flags)}")
    log("groups done")


if __name__ == "__main__":
    main()
