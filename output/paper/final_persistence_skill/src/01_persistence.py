"""Persistence transitions, economic thresholds, deciles, frontiers, and a split-sample forecast.

Cohorts are the ones already defined, plus the pre-specified activity and drop-three
screens used in the v8 rolling tests. No new profitability threshold is chosen
after seeing a result. Inactivity is a separate state and is not a loss.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import CAP, DATA, DIAG, FLAGS, KW, SEED, TABLES  # noqa: E402

FLOORS = (10, 20, 50, 100, 150, 200, 250, 300, 350, 400, 500)
BUYS = (10_000, 25_000, 50_000, 100_000, 250_000, 500_000, 1_000_000)
CUTS = (0, 100, 1_000, 10_000, 100_000)


def log(msg: str) -> None:
    print(msg, flush=True)


def on(frame: pd.DataFrame, col: str) -> pd.Series:
    return frame[col].eq(True)


def state(pnl: pd.Series, fixtures: pd.Series) -> pd.Series:
    out = pd.Series(np.where(fixtures.fillna(0) <= 0, "inactive", np.where(pnl > 0, "positive", np.where(pnl < 0, "negative", "flat"))), index=pnl.index)
    return out


def conc(values: np.ndarray) -> dict:
    v = np.sort(values[np.isfinite(values)])
    pos = v[v > 0][::-1]
    neg = v[v < 0]
    abs_loss = np.sort(-neg)[::-1] if len(neg) else np.array([])

    def n_for(arr, share):
        if arr.size == 0 or arr.sum() <= 0:
            return None
        c = np.cumsum(arr) / arr.sum()
        return int(np.searchsorted(c, share) + 1)

    def top(arr, k):
        return float(arr[:k].sum()) if arr.size else 0.0

    return {
        "n": int(v.size),
        "gains": float(pos.sum()) if pos.size else 0.0,
        "losses": float(neg.sum()) if neg.size else 0.0,
        "net": float(v.sum()) if v.size else 0.0,
        "median": float(np.median(v)) if v.size else None,
        "mean": float(v.mean()) if v.size else None,
        "n_positive": int((v > 0).sum()),
        "wallets_for_half_gains": n_for(pos, 0.5),
        "wallets_for_half_losses": n_for(abs_loss, 0.5),
        "top1_gain": top(pos, 1),
        "top2_gain": top(pos, 2),
        "top5_gain": top(pos, 5),
        "top10_gain": top(pos, 10),
        "top1_loss": -top(abs_loss, 1),
        "top5_loss": -top(abs_loss, 5),
        "top10_loss": -top(abs_loss, 10),
    }


def thresholds(pnl: pd.Series, buy: pd.Series) -> dict:
    active = pnl.notna()
    out = {"n": int(active.sum()), "buy": float(buy.sum()), "pnl": float(pnl.sum())}
    out["bp"] = float(pnl.sum() / buy.sum() * 1e4) if buy.sum() else None
    out["median"] = float(pnl.median()) if len(pnl) else None
    out["mean"] = float(pnl.mean()) if len(pnl) else None
    rate = np.where(buy > 0, pnl / buy, np.nan)
    out["median_per_buy"] = float(np.nanmedian(rate)) if np.isfinite(rate).any() else None
    for c in CUTS:
        out[f"n_gt_{int(c)}"] = int((pnl > c).sum())
    out.update({f"dist_{k}": v for k, v in conc(pnl.to_numpy(float)).items()})
    return out


def transition(df: pd.DataFrame, origin: str, score: str, label: str) -> list[dict]:
    o_state = state(df[f"{origin}_pnl"], df[f"{origin}_fixtures"])
    s_state = state(df[f"{score}_pnl"], df[f"{score}_fixtures"])
    rows = []
    for a in ("positive", "negative", "flat"):
        for b in ("positive", "negative", "flat", "inactive"):
            m = (o_state == a) & (s_state == b)
            sub = df.loc[m]
            continued = b != "inactive"
            rows.append({
                "cohort": label,
                "origin": origin,
                "score": score,
                "from_state": a,
                "to_state": b,
                "n": int(m.sum()),
                "origin_buy": float(sub[f"{origin}_buy"].sum()),
                "score_buy": float(sub[f"{score}_buy"].sum()) if continued else 0.0,
                "score_pnl": float(sub[f"{score}_pnl"].sum()) if continued else 0.0,
            })
    return rows


def score_block(df: pd.DataFrame, score: str, label: str, slice_name: str) -> dict:
    active = df[f"{score}_fixtures"].fillna(0) > 0
    cont = df.loc[active]
    idle = df.loc[~active]
    block = thresholds(cont[f"{score}_pnl"], cont[f"{score}_buy"])
    block.update({
        "cohort": label,
        "slice": slice_name,
        "score": score,
        "n_selected": int(len(df)),
        "n_active": int(active.sum()),
        "n_inactive": int((~active).sum()),
        "inactive_origin_buy": float(idle[f"{score}_buy"].sum()) if score in df else 0.0,
        "selected_origin_note": "inactive wallets are excluded from pnl and from the rate",
    })
    # The inactive have zero score buy by construction of the panel.
    block["inactive_origin_buy"] = float(idle["early_buy"].sum()) if "early_buy" in idle else 0.0
    return block


def drop_named(df: pd.DataFrame, how: str) -> pd.DataFrame:
    if how == "all":
        return df
    if how == "ex_p001":
        return df.loc[~on(df, "is_p001")]
    if how == "ex_both":
        return df.loc[~on(df, "is_p001") & ~on(df, "is_l001")]
    if how == "ex_p001_p002":
        return df.loc[~on(df, "is_p001") & ~on(df, "is_p002")]
    raise KeyError(how)


def ranks(df: pd.DataFrame, a: str, b: str, min_fix: int) -> dict:
    m = (df[f"{a}_fixtures"] >= min_fix) & (df[f"{b}_fixtures"] >= min_fix)
    sub = df.loc[m]
    out = {"pair": f"{a}_{b}", "min_fixtures": min_fix, "n": int(m.sum())}
    pairs = {
        "dollar": (sub[f"{a}_pnl"], sub[f"{b}_pnl"]),
        "per_buy": (sub[f"{a}_pnl"] / sub[f"{a}_buy"].replace(0, np.nan), sub[f"{b}_pnl"] / sub[f"{b}_buy"].replace(0, np.nan)),
    }
    for name, (x, y) in pairs.items():
        ok = x.notna() & y.notna() & np.isfinite(x) & np.isfinite(y)
        if ok.sum() < 20:
            out[name] = None
            continue
        sp = stats.spearmanr(x[ok], y[ok])
        kd = stats.kendalltau(x[ok], y[ok])
        out[name] = {"n": int(ok.sum()), "spearman": float(sp.statistic), "spearman_p": float(sp.pvalue), "kendall": float(kd.statistic), "kendall_p": float(kd.pvalue)}
    return out


def logit_irls(X: np.ndarray, y: np.ndarray, l2: float = 1.0, niter: int = 40) -> np.ndarray:
    beta = np.zeros(X.shape[1])
    pen = np.eye(X.shape[1]) * l2
    pen[0, 0] = 0.0
    for _ in range(niter):
        eta = np.clip(X @ beta, -20, 20)
        p = 1 / (1 + np.exp(-eta))
        w = np.maximum(p * (1 - p), 1e-6)
        z = eta + (y - p) / w
        A = (X.T * w) @ X + pen
        beta = np.linalg.solve(A, (X.T * w) @ z)
    return beta


def auc(y: np.ndarray, score: np.ndarray) -> float:
    pos = score[y == 1]
    neg = score[y == 0]
    if pos.size == 0 or neg.size == 0:
        return float("nan")
    # Mann-Whitney
    all_s = np.concatenate([pos, neg])
    ranks = stats.rankdata(all_s)
    return float((ranks[: pos.size].sum() - pos.size * (pos.size + 1) / 2) / (pos.size * neg.size))


def forecast(df: pd.DataFrame) -> dict:
    """Fit on one half of wallets, score the other half. Features are spring only."""
    m = (df.early_fixtures >= 10) & (df.late_fixtures >= 1) & (df.early_buy > 0) & (df.late_buy > 0)
    sub = df.loc[m].copy()
    rng = np.random.default_rng(SEED)
    sub["fold"] = rng.random(len(sub)) < 0.5
    sub["early_rate"] = sub.early_pnl / sub.early_buy
    sub["late_rate"] = sub.late_pnl / sub.late_buy
    sub["log_buy"] = np.log(sub.early_buy)
    sub["log_fix"] = np.log(sub.early_fixtures.clip(lower=1))
    feature_sets = {
        "pnl": ["early_pnl"],
        "pnl_scale": ["early_pnl", "log_buy"],
        "pnl_scale_activity": ["early_pnl", "log_buy", "log_fix"],
        "plus_mix": ["early_pnl", "log_buy", "log_fix", "early_family_hhi", "early_sports"],
        "plus_execution": ["early_pnl", "log_buy", "log_fix", "early_family_hhi", "early_sports", "early_maker", "early_pre"],
    }
    train = sub.loc[sub.fold]
    test = sub.loc[~sub.fold]
    out = {"n_train": int(len(train)), "n_test": int(len(test)), "seed": SEED, "eligibility": "at least 10 spring fixtures and a trade in the autumn"}
    rows = []
    for target_name, ytr_all, yte_all in (
        ("gt_1000", (train.late_pnl > 1000).to_numpy(float), (test.late_pnl > 1000).to_numpy(float)),
        ("gt_10000", (train.late_pnl > 10000).to_numpy(float), (test.late_pnl > 10000).to_numpy(float)),
        ("positive", (train.late_pnl > 0).to_numpy(float), (test.late_pnl > 0).to_numpy(float)),
    ):
        base = float(yte_all.mean())
        for name, cols in feature_sets.items():
            def design(frame, cols=cols):
                X = frame[cols].apply(pd.to_numeric, errors="coerce").fillna(0).to_numpy(float)
                mu = X.mean(0)
                sd = X.std(0)
                sd[sd == 0] = 1
                X = (X - mu) / sd
                return np.column_stack([np.ones(len(X)), X]), mu, sd
            Xtr, mu, sd = design(train)
            beta = logit_irls(Xtr, ytr_all)
            Xte = test[cols].apply(pd.to_numeric, errors="coerce").fillna(0).to_numpy(float)
            Xte = np.column_stack([np.ones(len(Xte)), (Xte - mu) / sd])
            eta = np.clip(Xte @ beta, -20, 20)
            p = 1 / (1 + np.exp(-eta))
            brier = float(np.mean((p - yte_all) ** 2))
            brier_base = float(np.mean((base - yte_all) ** 2))
            # calibration by predicted-probability quintile
            try:
                q = pd.qcut(p, 5, labels=False, duplicates="drop")
            except ValueError:
                q = np.zeros(len(p), dtype=int)
            cal = []
            for i in sorted(set(q)):
                cal.append({"bin": int(i), "n": int((q == i).sum()), "mean_predicted": float(p[q == i].mean()), "actual_rate": float(yte_all[q == i].mean())})
            rows.append({
                "target": target_name,
                "model": name,
                "base_rate": base,
                "auc": auc(yte_all, p),
                "brier": brier,
                "brier_base": brier_base,
                "brier_improvement": brier_base - brier,
                "calibration": cal,
            })
    # Dollar ranking on the test half: spring rate versus autumn rate, and a scale-only baseline.
    sp = stats.spearmanr(test.early_rate, test.late_rate)
    sp_buy = stats.spearmanr(test.log_buy, test.late_pnl)
    sp_pnl = stats.spearmanr(test.early_pnl, test.late_pnl)
    # Pre-specified deciles on the full eligible set, not fitted.
    elig = df.loc[(df.early_fixtures >= 10)].copy()
    elig["decile_pnl"] = pd.qcut(elig.early_pnl.rank(method="first"), 10, labels=False) + 1
    elig["decile_buy"] = pd.qcut(elig.early_buy.rank(method="first"), 10, labels=False) + 1
    elig["decile_rate"] = pd.qcut((elig.early_pnl / elig.early_buy).rank(method="first"), 10, labels=False) + 1
    decile_rows = []
    for kind, col in (("spring_pnl", "decile_pnl"), ("spring_buy", "decile_buy"), ("spring_rate", "decile_rate")):
        for d, g in elig.groupby(col):
            active = g.late_fixtures.fillna(0) > 0
            cont = g.loc[active]
            decile_rows.append({
                "rank_by": kind,
                "decile": int(d),
                "n": int(len(g)),
                "n_active_autumn": int(active.sum()),
                "n_inactive": int((~active).sum()),
                "autumn_pnl": float(cont.late_pnl.sum()),
                "autumn_buy": float(cont.late_buy.sum()),
                "autumn_bp": float(cont.late_pnl.sum() / cont.late_buy.sum() * 1e4) if cont.late_buy.sum() else None,
                "share_positive": float((cont.late_pnl > 0).mean()) if len(cont) else None,
                "share_gt_1000": float((cont.late_pnl > 1000).mean()) if len(cont) else None,
                "share_gt_10000": float((cont.late_pnl > 10000).mean()) if len(cont) else None,
                "median_pnl": float(cont.late_pnl.median()) if len(cont) else None,
                "spring_buy": float(g.early_buy.sum()),
            })
    out["models"] = rows
    out["test_spearman_rate"] = {"statistic": float(sp.statistic), "n": int(len(test))}
    out["test_spearman_spring_pnl_vs_autumn_pnl"] = {"statistic": float(sp_pnl.statistic), "n": int(len(test))}
    out["test_spearman_log_buy_vs_autumn_pnl"] = {"statistic": float(sp_buy.statistic), "n": int(len(test))}
    return out, decile_rows


def frontier(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for k in FLOORS:
        base = df.loc[(df.early_fixtures >= k) & (df.late_fixtures >= k)]
        for slice_name, sub0 in (
            ("all", base),
            ("ex_p001", drop_named(base, "ex_p001")),
            ("ex_p001_l001", drop_named(base, "ex_both")),
        ):
            # Drop-three and the profit sums are properties of the wallets, so
            # excluding a wallet removes its profit. Eligible counts move with it.
            raw = (sub0.early_pnl > 0) & (sub0.late_pnl > 0)
            d3 = (sub0.early_drop3 > 0) & (sub0.late_drop3 > 0)
            club = sub0.early_pnl + sub0.late_pnl
            survivors = sub0.loc[d3]
            rows.append({
                "kind": "fixtures",
                "threshold": k,
                "slice": slice_name,
                "eligible": int(len(sub0)),
                "positive_both": int(raw.sum()),
                "drop3": int(d3.sum()),
                "club_pnl_all_eligible": float(club.sum()),
                "club_pnl_drop3": float((survivors.early_pnl + survivors.late_pnl).sum()) if len(survivors) else 0.0,
                "median_drop3": float((survivors.early_pnl + survivors.late_pnl).median()) if len(survivors) else None,
                "median_buy_drop3": float((survivors.early_buy + survivors.late_buy).median()) if len(survivors) else None,
                "n_drop3_gt_1000": int(((survivors.early_pnl + survivors.late_pnl) > 1000).sum()) if len(survivors) else 0,
                "n_drop3_gt_10000": int(((survivors.early_pnl + survivors.late_pnl) > 10000).sum()) if len(survivors) else 0,
                "n_drop3_gt_100000": int(((survivors.early_pnl + survivors.late_pnl) > 100000).sum()) if len(survivors) else 0,
            })
    for b in BUYS:
        base = df.loc[(df.early_fixtures >= 10) & (df.late_fixtures >= 10) & (df.early_buy >= b) & (df.early_drop3 > 0) & (df.late_drop3 > 0)]
        for slice_name, sub in (
            ("all", base),
            ("ex_p001", drop_named(base, "ex_p001")),
            ("ex_p001_p002", drop_named(base, "ex_p001_p002")),
        ):
            club = sub.early_pnl + sub.late_pnl
            rows.append({
                "kind": "early_buy",
                "threshold": b,
                "slice": slice_name,
                "eligible": int(len(sub)),
                "positive_both": int(len(sub)),
                "drop3": int(len(sub)),
                "club_pnl_all_eligible": float(club.sum()) if len(sub) else 0.0,
                "club_pnl_drop3": float(club.sum()) if len(sub) else 0.0,
                "median_drop3": float(club.median()) if len(sub) else None,
                "median_buy_drop3": float((sub.early_buy + sub.late_buy).median()) if len(sub) else None,
                "n_drop3_gt_1000": int((club > 1000).sum()) if len(sub) else 0,
                "n_drop3_gt_10000": int((club > 10000).sum()) if len(sub) else 0,
                "n_drop3_gt_100000": int((club > 100000).sum()) if len(sub) else 0,
            })
    return pd.DataFrame(rows)


def main() -> None:
    for p in (DATA, TABLES, DIAG):
        p.mkdir(parents=True, exist_ok=True)
    k = pd.read_parquet(KW)
    flags = pd.read_parquet(FLAGS)
    for c in k.columns:
        if c != "proxy_wallet":
            k[c] = pd.to_numeric(k[c], errors="coerce")
    df = k.merge(flags, on="proxy_wallet", how="left")
    for c in flags.columns:
        if c != "proxy_wallet" and c != "group191":
            df[c] = df[c].eq(True)
    cap = pd.read_parquet(CAP)
    cap = cap.loc[cap["mode"].eq("grace_60"), ["proxy_wallet", "avg", "peak"]]
    df = df.merge(cap, on="proxy_wallet", how="left")
    log(f"panel {len(df):,} capital rows {int(df['avg'].notna().sum())}")

    l001 = df.loc[on(df, "is_l001")].iloc[0]
    p001 = df.loc[on(df, "is_p001")].iloc[0]
    named = {
        "L001_early_fixtures": int(l001.early_fixtures),
        "L001_middle_fixtures": int(l001.middle_fixtures),
        "L001_late_fixtures": int(l001.late_fixtures),
        "L001_early_drop3": float(l001.early_drop3),
        "L001_late_drop3": float(l001.late_drop3),
        "L001_in_strict_28": bool(l001.is_p5),
        "P001_in_strict_28": bool(p001.is_p5),
        "P001_early_fixtures": int(p001.early_fixtures),
        "P001_late_fixtures": int(p001.late_fixtures),
    }
    log(json.dumps(named))

    cohorts = {
        "spring_traded": df.loc[df.early_fixtures >= 1],
        "spring_ge10": df.loc[df.early_fixtures >= 10],
        "spring_selected_40": df.loc[(df.early_fixtures >= 40) & (df.early_drop3 > 0)],
        "spring_selected_100": df.loc[(df.early_fixtures >= 100) & (df.early_drop3 > 0)],
        "pre_august_64": df.loc[(df.early_fixtures >= 50) & (df.middle_fixtures >= 50) & (df.early_drop3 > 0) & (df.middle_drop3 > 0)],
        "spring_and_wc_drop3_40": df.loc[(df.early_fixtures >= 40) & (df.middle_fixtures >= 40) & (df.early_drop3 > 0) & (df.middle_drop3 > 0)],
        "retrospective_28": df.loc[on(df, "is_p5")],
        "retrospective_91": df.loc[on(df, "is_91")],
        "large_191": df.loc[on(df, "is_191")],
        "wc_ge10": df.loc[df.middle_fixtures >= 10],
    }
    # Identity checks against the v8 report.
    c64 = cohorts["pre_august_64"]
    checks = {
        "n_64": int(len(c64)),
        "late_pnl_64": float(c64.late_pnl.sum()),
        "late_buy_64": float(c64.late_buy.sum()),
        "inactive_64": int((c64.late_fixtures.fillna(0) == 0).sum()),
        "n_28": int(len(cohorts["retrospective_28"])),
        "club_28": float((cohorts["retrospective_28"].early_pnl + cohorts["retrospective_28"].late_pnl).sum()),
        "n_91": int(len(cohorts["retrospective_91"])),
        "club_91": float((cohorts["retrospective_91"].early_pnl + cohorts["retrospective_91"].late_pnl).sum()),
        "n_191": int(len(cohorts["large_191"])),
        "season_191": float(cohorts["large_191"].season_pnl.sum()),
        "population": int(len(df)),
    }
    log("checks " + json.dumps(checks))
    if checks["n_64"] != 64 or abs(checks["late_pnl_64"] - 37849) > 2:
        raise SystemExit("64-wallet screen did not reproduce")
    if checks["n_28"] != 28 or checks["n_191"] != 191:
        raise SystemExit("cohort headcount failed")

    matrix = []
    blocks = []
    for label, sub in cohorts.items():
        if label == "wc_ge10":
            matrix.extend(transition(sub, "middle", "late", label))
            for how in ("all", "ex_p001", "ex_both"):
                blocks.append(score_block(drop_named(sub, how), "late", label, how))
            continue
        matrix.extend(transition(sub, "early", "middle", label))
        matrix.extend(transition(sub, "early", "late", label))
        for score in ("middle", "late"):
            for how in ("all", "ex_p001", "ex_both"):
                blocks.append(score_block(drop_named(sub, how), score, label, how))

    # World Cup to autumn also for the spring-selected groups is already in middle score.
    # Spring+WC selected is prospective for autumn only.
    pd.DataFrame(matrix).to_csv(TABLES / "table_transitions.csv", index=False)
    pd.DataFrame(blocks).to_csv(TABLES / "table_score_blocks.csv", index=False)

    rank_rows = []
    for a, b in (("early", "middle"), ("early", "late"), ("middle", "late")):
        for nfix in (10, 20, 100):
            rank_rows.append(ranks(df, a, b, nfix))
    # Outstanding-cost rank, only where the wallet file has a stock. Season, not a period.
    have = df.loc[on(df, "is_191") & df["avg"].notna() & (df["avg"] > 0) & df.season_buy.gt(0)]
    if len(have) > 20:
        r = have.season_pnl / have["avg"]
        rank_rows.append({
            "pair": "season_pnl_vs_pnl_over_grace60_avg",
            "min_fixtures": None,
            "n": int(len(have)),
            "dollar": {
                "spearman_pnl_vs_avg": float(stats.spearmanr(have.season_pnl, have["avg"]).statistic),
                "spearman_pnl_vs_pnl_over_avg": float(stats.spearmanr(have.season_pnl, r).statistic),
                "note": "grace_60 wallet file from the close-out, not the primary kickoff-plus-four-hour clock",
            },
        })
    (DATA / "rank_correlations.json").write_text(json.dumps(rank_rows, indent=2))

    fc, deciles = forecast(df)
    (DATA / "forecast_split.json").write_text(json.dumps(fc, indent=2))
    pd.DataFrame(deciles).to_csv(TABLES / "table_deciles.csv", index=False)
    # Decile capital coverage
    elig = df.loc[df.early_fixtures >= 10].copy()
    elig["decile_pnl"] = pd.qcut(elig.early_pnl.rank(method="first"), 10, labels=False) + 1
    cov = elig.groupby("decile_pnl")["avg"].apply(lambda s: int(s.notna().sum())).to_dict()
    (DATA / "decile_capital_coverage.json").write_text(json.dumps({str(k): int(v) for k, v in cov.items()}))

    fr = frontier(df)
    fr.to_csv(TABLES / "table_frontiers.csv", index=False)

    # Group distribution inside the 191.
    order = ["P001", "L001", "persistent_maker", "reversing_maker", "other_maker", "other_outside_105"]
    # group191 values
    log("group191 " + str(df.loc[on(df, "is_191"), "group191"].value_counts().to_dict()))
    grows = []
    for g, sub in df.loc[on(df, "is_191")].groupby(df.loc[on(df, "is_191"), "group191"].fillna("missing")):
        club = sub.early_pnl + sub.late_pnl
        rec = {"group": g, "n": int(len(sub)), "season_pnl": float(sub.season_pnl.sum()), "season_buy": float(sub.season_buy.sum()),
               "early_pnl": float(sub.early_pnl.sum()), "middle_pnl": float(sub.middle_pnl.sum()), "late_pnl": float(sub.late_pnl.sum()),
               "n_positive_season": int((sub.season_pnl > 0).sum()), "median_season": float(sub.season_pnl.median()),
               "mean_season": float(sub.season_pnl.mean())}
        rec.update({f"c_{k}": v for k, v in conc(sub.season_pnl.to_numpy(float)).items()})
        grows.append(rec)
    pd.DataFrame(grows).to_csv(TABLES / "table_191_groups.csv", index=False)
    (DATA / "named_fixtures.json").write_text(json.dumps(named, indent=2))
    (DATA / "checks.json").write_text(json.dumps(checks, indent=2))
    log("persistence done")


if __name__ == "__main__":
    main()
