"""Reproduce the baseline and add the distribution, fixture, and forward-window results.

The rolling screen is fixed here, before the results are inspected:

- A wallet is selected on a past window if it has at least 40 resolved fixtures
  in that window and the sum of fixture profits after deleting the three largest
  is still positive. A second, also prespecified, row uses 100 fixtures.
- The next window is the score. A wallet with no purchase in the score window
  is inactive. Inactivity is counted, and it is not entered as a loss.
- The two activity floors are both reported. Neither is chosen afterwards.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import COND, DATA, DIAG, FEAT, FLAGS, FX, KW, SM, TABLES, WCND, WTOK  # noqa: E402

MINS = (40, 100)
FLOORS = [10, 20, 50, 100, 150, 200, 250, 300, 350, 400, 500]
BUYS = [10_000, 25_000, 50_000, 100_000, 250_000, 500_000, 1_000_000]
SLICES = [
    ("jan_mar_to_april", ["2026-01", "2026-02", "2026-03"], ["2026-04"]),
    ("jan_apr_to_may", ["2026-01", "2026-02", "2026-03", "2026-04"], ["2026-05"]),
    ("jan_may_to_world_cup", ["2026-01", "2026-02", "2026-03", "2026-04", "2026-05"], ["2026-06", "2026-07"]),
    ("jan_jul_to_august", ["2026-01", "2026-02", "2026-03", "2026-04", "2026-05", "2026-06", "2026-07"], ["2026-08"]),
    ("jan_aug_to_september", ["2026-01", "2026-02", "2026-03", "2026-04", "2026-05", "2026-06", "2026-07", "2026-08"], ["2026-09"]),
    ("jan_sep_to_october", ["2026-01", "2026-02", "2026-03", "2026-04", "2026-05", "2026-06", "2026-07", "2026-08", "2026-09"], ["2026-10"]),
]


def log(msg: str) -> None:
    print(msg, flush=True)


def drop3(v: np.ndarray) -> float:
    if v.size <= 3:
        return 0.0
    top = np.partition(v, v.size - 3)[-3:].sum()
    return float(v.sum() - top)


def drop_k(v: np.ndarray, k: int) -> float:
    if v.size <= k:
        return 0.0
    top = np.partition(v, v.size - k)[-k:].sum()
    return float(v.sum() - top)


def conc_curve(x: np.ndarray) -> dict:
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    pos = np.sort(x[x > 0])[::-1]
    neg = np.sort(x[x < 0])
    gains = float(pos.sum()) if len(pos) else 0.0
    losses = float(neg.sum()) if len(neg) else 0.0

    def n_for(arr, total, frac, reverse_loss=False):
        if total == 0:
            return None
        c = np.cumsum(arr)
        target = frac * total
        return int(np.searchsorted(c, target) + 1)

    out = {
        "n": int(len(x)),
        "n_positive": int((x > 0).sum()),
        "n_negative": int((x < 0).sum()),
        "sum": float(x.sum()) if len(x) else 0.0,
        "mean": float(x.mean()) if len(x) else None,
        "median": float(np.median(x)) if len(x) else None,
        "gains": gains,
        "losses": losses,
    }
    for k in (1, 2, 5, 10, 25, 50, 100):
        out[f"top{k}_gains"] = float(pos[:k].sum()) if len(pos) else 0.0
        out[f"top{k}_losses"] = float(neg[:k].sum()) if len(neg) else 0.0
        out[f"sum_without_top{k}_winners"] = float(x.sum() - pos[:k].sum()) if len(x) else 0.0
        out[f"sum_without_top{k}_losers"] = float(x.sum() - neg[:k].sum()) if len(x) else 0.0
    out["wallets_for_50_of_gains"] = n_for(pos, gains, 0.5)
    out["wallets_for_75_of_gains"] = n_for(pos, gains, 0.75)
    out["wallets_for_90_of_gains"] = n_for(pos, gains, 0.9)
    out["wallets_for_50_of_losses"] = n_for(neg, losses, 0.5)
    out["wallets_for_90_of_losses"] = n_for(neg, losses, 0.9)
    return out


def main() -> None:
    for p in (DATA, TABLES, DIAG):
        p.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    con.execute("set memory_limit='6GB'")
    con.execute("set threads=4")
    flags = pd.read_parquet(FLAGS)
    p001 = flags.loc[flags.is_p001, "proxy_wallet"].iloc[0]
    l001 = flags.loc[flags.is_l001, "proxy_wallet"].iloc[0]
    p002 = flags.loc[flags.is_p002, "proxy_wallet"].iloc[0]

    ident = con.execute(f"""
        select
          (select count(*) from '{SM}') wallets,
          (select count(distinct fixture_id) from '{COND}') fixtures,
          (select count(*) from '{COND}') conditions,
          (select sum(pnl) from '{SM}') pnl,
          (select sum(taker_fee) from '{SM}') fee,
          (select sum(buy_notional) from '{SM}') buy,
          (select sum(case when pnl>0 then pnl end) from '{SM}') gains,
          (select sum(case when pnl<0 then pnl end) from '{SM}') losses,
          (select count(*) from '{SM}' where pnl>0) n_pos
    """).fetchdf().iloc[0].to_dict()
    ident = {k: float(v) for k, v in ident.items()}
    ident["pnl_before_fees"] = ident["pnl"] + ident["fee"]
    (DATA / "population_check.json").write_text(json.dumps(ident, indent=2))
    log(f"wallets {ident['wallets']:.0f} pnl {ident['pnl']:.0f} fee {ident['fee']:.0f}")

    k = pd.read_parquet(KW)
    for c in k.columns:
        if c != "proxy_wallet":
            k[c] = pd.to_numeric(k[c], errors="coerce")
    ids191 = set(flags.loc[flags.is_191, "proxy_wallet"])
    d191 = k[k.proxy_wallet.isin(ids191)].copy()
    assert len(d191) == 191
    curve = conc_curve(d191.season_pnl.fillna(0).to_numpy())
    # Named removals.
    for label, drop in (
        ("without_p001", {p001}),
        ("without_l001", {l001}),
        ("without_both", {p001, l001}),
    ):
        sub = d191[~d191.proxy_wallet.isin(drop)]
        curve[label] = float(sub.season_pnl.fillna(0).sum())
        curve[label + "_n_positive"] = int((sub.season_pnl > 0).sum())
    (DATA / "concentration_191.json").write_text(json.dumps(curve, indent=2))
    log(f"191 sum {curve['sum']:.0f} without both {curve['without_both']:.0f}")

    # Fees and gross profit for the named groups, from the wallet summary.
    sm = pd.read_parquet(SM, columns=["proxy_wallet", "pnl", "taker_fee", "buy_notional", "sell_notional",
                                      "maker_buy_share", "pre_match_buy_share", "vwap_entry", "sell_share_of_buys"])
    named = {
        "p001": {p001},
        "l001": {l001},
        "p002": {p002},
        "other_27": set(flags.loc[flags.is_p5 & ~flags.is_p001, "proxy_wallet"]),
        "remaining_26": set(flags.loc[flags.is_p5 & ~flags.is_p001 & ~flags.is_p002, "proxy_wallet"]),
        "other_189": set(flags.loc[flags.is_191 & ~flags.is_p001 & ~flags.is_l001, "proxy_wallet"]),
        "persistent_17": set(flags.loc[flags.group191 == "other_persistent_17", "proxy_wallet"]),
        "reversing_38": set(flags.loc[flags.is_38, "proxy_wallet"]),
        "other_29": set(flags.loc[flags.is_29, "proxy_wallet"]),
        "outside_105": set(flags.loc[flags.group191 == "other_outside_105", "proxy_wallet"]),
        "all_191": ids191,
        "strict_28": set(flags.loc[flags.is_p5, "proxy_wallet"]),
        "group_91": set(flags.loc[flags.is_91, "proxy_wallet"]),
        "symmetric_31": set(flags.loc[flags.is_31, "proxy_wallet"]),
    }
    fee_rows = []
    for name, ids in named.items():
        sub = sm[sm.proxy_wallet.isin(ids)]
        pnl = float(sub.pnl.sum())
        fee = float(sub.taker_fee.sum())
        fee_rows.append({
            "group": name, "n": int(sub.proxy_wallet.nunique()),
            "pnl_after_fees": pnl, "taker_fee": fee, "pnl_before_fees": pnl + fee,
            "buy": float(sub.buy_notional.sum()), "sell": float(sub.sell_notional.sum()),
            "bp_after_fees": pnl / float(sub.buy_notional.sum()) * 1e4 if sub.buy_notional.sum() else None,
        })
    pd.DataFrame(fee_rows).to_csv(TABLES / "table_fees_by_group.csv", index=False)

    # Fixture panel for the groups we decompose, plus the whole tracked set for the forward screens.
    log("loading fixture rows")
    fx = con.execute(f"""
        select proxy_wallet, fixture_id, sport, kickoff_month,
               resolved_pnl pnl, buy_notional buy, sell_notional sell,
               maker_buy_notional, pre_buy_notional, taker_fee
        from '{FX}'
        where resolved_pnl is not null
    """).fetchdf()
    log(f"fixture rows {len(fx):,}")

    def period_of(month: str) -> str:
        if month <= "2026-05":
            return "early"
        if month <= "2026-07":
            return "middle"
        if month <= "2026-10":
            return "late"
        return "other"

    fx["period"] = fx.kickoff_month.map(period_of)

    # P001 and L001 by competition and by fixture.
    profiles = []
    deletions = []
    for label, wallet in (("P001", p001), ("L001", l001), ("P002", p002)):
        sub = fx[fx.proxy_wallet == wallet]
        for (period, sport), g in sub.groupby(["period", "sport"]):
            profiles.append({
                "wallet": label, "period": period, "sport": sport,
                "fixtures": int(g.fixture_id.nunique()),
                "buy": float(g.buy.sum()), "sell": float(g.sell.sum()),
                "pnl": float(g.pnl.sum()), "fee": float(g.taker_fee.sum()),
                "maker_share": float(g.maker_buy_notional.sum() / g.buy.sum()) if g.buy.sum() else None,
                "pre_share": float(g.pre_buy_notional.sum() / g.buy.sum()) if g.buy.sum() else None,
            })
        for period, g in sub.groupby("period"):
            v = g.pnl.to_numpy()
            order = np.argsort(v)[::-1]
            top_share = {}
            for n in (1, 3, 5, 10):
                deletions.append({
                    "wallet": label, "period": period, "drop": n,
                    "pnl_after": drop_k(v, n),
                    "pnl_all": float(v.sum()),
                    "top_sum": float(v[order][:n].sum()) if len(v) else 0.0,
                    "fixtures": int(len(v)),
                })
            # Ranked fixture file, top and bottom, no addresses beyond the label.
            ranked = g.sort_values("pnl", ascending=False)
            keep = pd.concat([ranked.head(15), ranked.tail(5)])
            keep = keep.assign(wallet=label, rank_side=np.where(keep.pnl >= ranked.pnl.iloc[min(14, len(ranked)-1)], "largest", "smallest"))
            keep[["wallet", "period", "sport", "fixture_id", "pnl", "buy", "sell"]].to_csv(
                TABLES / f"fixtures_{label}_{period}.csv", index=False)
    pd.DataFrame(profiles).to_csv(TABLES / "table_account_by_competition.csv", index=False)
    pd.DataFrame(deletions).to_csv(TABLES / "table_account_fixture_deletion.csv", index=False)

    # Family for the three accounts.
    fam = con.execute(f"""
        select c.proxy_wallet, c.family,
               case when cast(strftime(to_timestamp(c.kickoff), '%Y-%m') as varchar) <= '2026-05' then 'early'
                    when cast(strftime(to_timestamp(c.kickoff), '%Y-%m') as varchar) <= '2026-07' then 'middle'
                    else 'late' end period,
               sum(c.buy_notional) buy, sum(c.sell_notional) sell, sum(c.pnl) pnl,
               sum(c.taker_fee) fee, count(*) conditions
        from '{WCND}' c
        where c.proxy_wallet in ('{p001}', '{l001}', '{p002}')
          and c.status = 'resolved'
        group by 1, 2, 3
    """).fetchdf()
    fam["wallet"] = np.where(fam.proxy_wallet == p001, "P001", np.where(fam.proxy_wallet == l001, "L001", "P002"))
    fam.drop(columns=["proxy_wallet"]).to_csv(TABLES / "table_account_by_family.csv", index=False)

    # The other 27: club profit distribution and whether each stays positive after deletions.
    p5 = set(flags.loc[flags.is_p5, "proxy_wallet"])
    other = fx[fx.proxy_wallet.isin(p5 - {p001})].copy()
    rows = []
    for w, g in other.groupby("proxy_wallet"):
        rec = {"wallet_slot": "other27"}
        if w == p002:
            rec["wallet_slot"] = "P002"
        for period in ("early", "middle", "late"):
            v = g.loc[g.period == period, "pnl"].to_numpy()
            rec[f"{period}_pnl"] = float(v.sum()) if len(v) else 0.0
            rec[f"{period}_buy"] = float(g.loc[g.period == period, "buy"].sum())
            rec[f"{period}_drop1"] = drop_k(v, 1) if len(v) else 0.0
            rec[f"{period}_drop3"] = drop3(v) if len(v) else 0.0
        rec["club"] = rec["early_pnl"] + rec["late_pnl"]
        rec["three"] = rec["club"] + rec["middle_pnl"]
        rows.append(rec)
    ind = pd.DataFrame(rows).sort_values("club", ascending=False)
    # Anonymise: P002 keeps its label, others O01...
    n = 0
    labels = []
    for slot in ind.wallet_slot:
        if slot == "P002":
            labels.append("P002")
        else:
            n += 1
            labels.append(f"O{n:02d}")
    ind.insert(0, "account", labels)
    ind.drop(columns=["wallet_slot"]).to_csv(TABLES / "table_other27_individuals.csv", index=False)
    summary_27 = {
        "n": int(len(ind)),
        "positive_all_three": int(((ind.early_pnl > 0) & (ind.middle_pnl > 0) & (ind.late_pnl > 0)).sum()),
        "wc_positive": int((ind.middle_pnl > 0).sum()),
        "club_positive_after_drop1_both": int(((ind.early_drop1 > 0) & (ind.late_drop1 > 0)).sum()),
        "club_positive_after_drop3_both": int(((ind.early_drop3 > 0) & (ind.late_drop3 > 0)).sum()),
        "club_sum": float(ind.club.sum()),
        "three_sum": float(ind.three.sum()),
        "p002_club": float(ind.loc[ind.account == "P002", "club"].iloc[0]),
        "without_p002_club": float(ind.loc[ind.account != "P002", "club"].sum()),
        "median_club": float(ind.club.median()),
        "over_10k": int((ind.club > 10_000).sum()),
        "over_50k": int((ind.club > 50_000).sum()),
        "over_100k": int((ind.club > 100_000).sum()),
    }
    (DATA / "other27_individual_summary.json").write_text(json.dumps(summary_27, indent=2))
    log(f"other 27 all-three {summary_27['positive_all_three']} drop3 both {summary_27['club_positive_after_drop3_both']}")

    # 91 distribution on the three periods.
    g91 = set(flags.loc[flags.is_91, "proxy_wallet"])
    a91 = k[k.proxy_wallet.isin(g91)].copy()
    a91["club"] = a91.early_pnl.fillna(0) + a91.late_pnl.fillna(0)
    ex = a91[~a91.proxy_wallet.isin({p001, p002})]
    dist91 = {
        "n": int(len(a91)),
        "positive_all_three": int(((a91.early_pnl > 0) & (a91.middle_pnl > 0) & (a91.late_pnl > 0)).sum()),
        "wc_positive": int((a91.middle_pnl > 0).sum()),
        "club": float(a91.club.sum()),
        "without_p001": float(a91.loc[a91.proxy_wallet != p001, "club"].sum()),
        "without_p001_p002": float(ex.club.sum()),
        "median": float(a91.club.median()),
        "over_1k": int((a91.club > 1_000).sum()),
        "over_10k": int((a91.club > 10_000).sum()),
        "over_50k": int((a91.club > 50_000).sum()),
        "over_100k": int((a91.club > 100_000).sum()),
    }
    (DATA / "group91_extended.json").write_text(json.dumps(dist91, indent=2))

    # Purchase-scale frontier among wallets with >=10 fixtures in each club window.
    e = k.early_fixtures.fillna(0)
    l = k.late_fixtures.fillna(0)
    both10 = (e >= 10) & (l >= 10)
    scale_rows = []
    for thr in BUYS:
        mask = both10 & (k.early_buy.fillna(0) >= thr) & (k.early_drop3 > 0) & (k.late_drop3 > 0)
        sub = k.loc[mask]
        club = sub.early_pnl.fillna(0) + sub.late_pnl.fillna(0)
        buy = sub.early_buy.fillna(0) + sub.late_buy.fillna(0)
        ex = sub[sub.proxy_wallet != p001]
        ex_club = ex.early_pnl.fillna(0) + ex.late_pnl.fillna(0)
        scale_rows.append({
            "early_purchases_at_least": thr,
            "wallets": int(len(sub)),
            "club_pnl": float(club.sum()),
            "club_pnl_without_p001": float(ex_club.sum()),
            "club_buy": float(buy.sum()),
            "bp": float(club.sum() / buy.sum() * 1e4) if buy.sum() else None,
            "median": float(club.median()) if len(sub) else None,
            "wc_positive": int((sub.middle_pnl > 0).sum()),
        })
    pd.DataFrame(scale_rows).to_csv(TABLES / "table_purchase_frontier.csv", index=False)

    # Fixture frontier with median, already known, plus median explicitly.
    front = []
    for kmin in FLOORS:
        both = (e >= kmin) & (l >= kmin)
        drop = both & (k.early_drop3 > 0) & (k.late_drop3 > 0)
        for label, mask in (("all", drop), ("without_p001", drop & (k.proxy_wallet != p001))):
            sub = k.loc[mask]
            club = sub.early_pnl.fillna(0) + sub.late_pnl.fillna(0)
            buy = sub.early_buy.fillna(0) + sub.late_buy.fillna(0)
            front.append({
                "min_fixtures": kmin, "slice": label,
                "eligible": int((both if label == "all" else both & (k.proxy_wallet != p001)).sum()),
                "raw_both_positive": int(((both & (k.early_pnl > 0) & (k.late_pnl > 0)) if label == "all"
                                          else (both & (k.early_pnl > 0) & (k.late_pnl > 0) & (k.proxy_wallet != p001))).sum()),
                "drop3": int(len(sub)),
                "club_pnl": float(club.sum()),
                "club_buy": float(buy.sum()),
                "bp": float(club.sum() / buy.sum() * 1e4) if buy.sum() else None,
                "median": float(club.median()) if len(sub) else None,
            })
    pd.DataFrame(front).to_csv(TABLES / "table_fixture_frontier.csv", index=False)

    # Transfer: rank correlation of period profits for wallets active in both.
    def spearman_periods(min_fix: int, a: str, b: str) -> dict:
        fa, fb = f"{a}_fixtures", f"{b}_fixtures"
        pa, pb = f"{a}_pnl", f"{b}_pnl"
        m = (k[fa].fillna(0) >= min_fix) & (k[fb].fillna(0) >= min_fix)
        sub = k.loc[m, [pa, pb]].dropna()
        if len(sub) < 5:
            return {"n": int(len(sub))}
        rho = float(sub[pa].corr(sub[pb], method="spearman"))
        return {
            "n": int(len(sub)),
            "spearman": rho,
            "both_positive": int(((sub[pa] > 0) & (sub[pb] > 0)).sum()),
            "a_positive_b_negative": int(((sub[pa] > 0) & (sub[pb] <= 0)).sum()),
            "sum_a": float(sub[pa].sum()),
            "sum_b": float(sub[pb].sum()),
        }
    transfer = {
        "early_middle_20": spearman_periods(20, "early", "middle"),
        "middle_late_20": spearman_periods(20, "middle", "late"),
        "early_late_20": spearman_periods(20, "early", "late"),
        "early_middle_100": spearman_periods(100, "early", "middle"),
        "note": "These are population associations among wallets that traded both periods. They are not estimated on the already selected 28.",
    }
    (DATA / "period_transfer.json").write_text(json.dumps(transfer, indent=2))
    log(f"transfer early-middle {transfer['early_middle_20']}")

    # Rolling screens. Work from the fixture frame, which is the resolved history.
    log("rolling screens")
    # Index fixture pnl by wallet for speed.
    fx_use = fx[fx.period.isin(["early", "middle", "late"])][["proxy_wallet", "kickoff_month", "pnl", "buy"]].copy()
    roll_rows = []
    rng = np.random.default_rng(20261105)
    for min_fix in MINS:
        for name, sel_months, ev_months in SLICES:
            sel = fx_use[fx_use.kickoff_month.isin(sel_months)]
            # Wallet arrays.
            selected = []
            for w, g in sel.groupby("proxy_wallet"):
                v = g.pnl.to_numpy()
                if v.size >= min_fix and drop3(v) > 0:
                    selected.append(w)
            selected = set(selected)
            ev = fx_use[fx_use.kickoff_month.isin(ev_months)]
            ev_w = ev.groupby("proxy_wallet").agg(pnl=("pnl", "sum"), buy=("buy", "sum"))
            traded = [w for w in selected if w in ev_w.index and ev_w.at[w, "buy"] > 0]
            inactive = len(selected) - len(traded)
            def pack(wallets, tag):
                if not wallets:
                    return {"screen": name, "min_fixtures": min_fix, "slice": tag, "n_selected": len(selected),
                            "n_traded": 0, "n_inactive": inactive}
                pnl = ev_w.loc[wallets, "pnl"].to_numpy()
                buy = ev_w.loc[wallets, "buy"].to_numpy()
                # Bootstrap the rate among traders.
                draws = rng.integers(0, len(pnl), size=(2000, len(pnl)))
                rate = np.where(buy[draws].sum(1) > 0, pnl[draws].sum(1) / buy[draws].sum(1) * 1e4, np.nan)
                return {
                    "screen": name, "min_fixtures": min_fix, "slice": tag,
                    "n_selected": int(len(selected) if tag == "all" else len(wallets) + (1 if p001 in selected and tag != "all" else 0)),
                    "n_traded": int(len(wallets)),
                    "n_inactive": int(inactive if tag == "all" else sum(1 for w in (selected - {p001}) if w not in ev_w.index or ev_w.at[w, "buy"] <= 0)),
                    "pnl": float(pnl.sum()),
                    "buy": float(buy.sum()),
                    "bp": float(pnl.sum() / buy.sum() * 1e4) if buy.sum() else None,
                    "n_positive": int((pnl > 0).sum()),
                    "median": float(np.median(pnl)),
                    "boot_p2_5": float(np.nanquantile(rate, 0.025)),
                    "boot_p97_5": float(np.nanquantile(rate, 0.975)),
                }
            # Fix n_selected properly.
            row_all = pack(traded, "all")
            row_all["n_selected"] = int(len(selected))
            row_all["n_inactive"] = int(inactive)
            traded_x = [w for w in traded if w != p001]
            row_x = pack(traded_x, "without_p001")
            row_x["n_selected"] = int(len(selected - {p001}))
            row_x["n_inactive"] = int(sum(1 for w in (selected - {p001}) if w not in set(traded_x)))
            roll_rows.extend([row_all, row_x])
            log(f"  {name} min {min_fix} traded {row_all['n_traded']} pnl {row_all.get('pnl')}")
    pd.DataFrame(roll_rows).to_csv(TABLES / "table_rolling_forward.csv", index=False)

    # Behaviour fingerprints from the wallet summary and the phase2a features, for the groups.
    feat = pd.read_parquet(FEAT, columns=["proxy_wallet", "frac_conditions_both_sides", "paired_cash", "unpaired_cash"])
    beh = sm.merge(feat, on="proxy_wallet", how="left")
    beh = beh.merge(flags[["proxy_wallet", "group191", "is_p001", "is_l001", "is_p002", "is_p5", "is_18", "is_31", "is_38", "is_91"]], on="proxy_wallet", how="inner")
    beh["high_price"] = np.nan  # filled from summary buy_ge_90 if present
    # buy_ge_90 is not in the columns we loaded. Reload a thin slice.
    ge = pd.read_parquet(SM, columns=["proxy_wallet", "buy_ge_90", "buy_notional"])
    beh = beh.drop(columns=["buy_notional"], errors="ignore").merge(ge, on="proxy_wallet", how="left")
    beh["high_price_share"] = beh.buy_ge_90 / beh.buy_notional.replace(0, np.nan)
    finger = []
    slices = {
        "P001": beh.is_p001, "L001": beh.is_l001, "P002": beh.is_p002,
        "other_27": beh.is_p5 & ~beh.is_p001,
        "persistent_18": beh.is_18, "symmetric_31": beh.is_31, "reversing_38": beh.is_38,
        "other_29": beh.group191 == "other_large_29",
        "outside_105": beh.group191 == "other_outside_105",
        "group_91": beh.is_91,
    }
    for name, mask in slices.items():
        sub = beh.loc[mask]
        for col in ("maker_buy_share", "pre_match_buy_share", "vwap_entry", "sell_share_of_buys", "high_price_share", "frac_conditions_both_sides"):
            s = sub[col].dropna()
            if s.empty:
                continue
            qs = s.quantile([0.25, 0.5, 0.75])
            finger.append({"group": name, "variable": col, "n": int(len(s)),
                           "mean": float(s.mean()), "p25": float(qs.loc[0.25]),
                           "p50": float(qs.loc[0.5]), "p75": float(qs.loc[0.75])})
    pd.DataFrame(finger).to_csv(TABLES / "table_fingerprints.csv", index=False)

    # Shares sold without a matching observed purchase, for the strict wallets.
    gap = con.execute(f"""
        select w.proxy_wallet,
               sum(w.sell_shares - w.buy_shares) excess_shares,
               sum(case when w.sell_shares > 0
                        then w.sell_notional * (w.sell_shares - w.buy_shares) / w.sell_shares
                        else 0 end) excess_proceeds
        from '{WTOK}' w
        where w.sell_shares > w.buy_shares + 1
        group by 1
    """).fetchdf()
    gap = gap.merge(flags[["proxy_wallet", "is_p001", "is_l001", "is_p002", "is_p5", "is_191"]], on="proxy_wallet", how="left")
    def gap_sum(mask):
        s = gap.loc[mask]
        return {"wallets": int(s.proxy_wallet.nunique()), "shares": float(s.excess_shares.sum()), "proceeds": float(s.excess_proceeds.sum())}
    gap_out = {
        "p001": gap_sum(gap.is_p001.fillna(False)),
        "l001": gap_sum(gap.is_l001.fillna(False)),
        "p002": gap_sum(gap.is_p002.fillna(False)),
        "other_26": gap_sum(gap.is_p5.fillna(False) & ~gap.is_p001.fillna(False) & ~gap.is_p002.fillna(False)),
        "other_189": gap_sum(gap.is_191.fillna(False) & ~gap.is_p001.fillna(False) & ~gap.is_l001.fillna(False)),
        "note": "Proceeds are the sale cash on shares with no observed purchase. No acquisition cost is assigned. The maximum overstatement of reported profit from treating these sales as costless is the proceeds figure, and only if a matching settlement charge was not already taken.",
    }
    (DATA / "excess_by_group.json").write_text(json.dumps(gap_out, indent=2))
    log(json.dumps(gap_out))
    log("core done")


if __name__ == "__main__":
    main()
