"""Period-by-period behaviour and price or family profit for the frozen accounts.

The wallet list is the 251 accounts already in the capital and flag file.
No new cohort is formed from the results.
"""
from __future__ import annotations

import sys
from pathlib import Path

import duckdb
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import COND, DATA, FLAGS, PCOND, SETTLE, TABLES, WTOK  # noqa: E402


def log(msg: str) -> None:
    print(msg, flush=True)


def main() -> None:
    DATA.mkdir(parents=True, exist_ok=True)
    TABLES.mkdir(parents=True, exist_ok=True)
    flags = pd.read_parquet(FLAGS)
    con = duckdb.connect()
    con.execute("set memory_limit='6GB'")
    con.execute("set threads=4")
    con.register("flags", flags)
    log("style conditions")
    cond = con.execute(f"""
        select f.group191, f.is_p001, f.is_l001, f.is_p002, f.is_p5, f.is_191, f.is_18, f.is_38, f.is_31, f.is_29, f.is_91,
               case when cast(strftime(to_timestamp(w.kickoff), '%Y-%m') as varchar) <= '2026-05' then 'early'
                    when cast(strftime(to_timestamp(w.kickoff), '%Y-%m') as varchar) <= '2026-07' then 'middle'
                    else 'late' end as win,
               w.proxy_wallet, w.family, w.sport,
               w.buy_notional buy, w.sell_notional sell, w.pnl, w.taker_fee,
               w.maker_buy_notional maker_buy, w.pre_buy_notional pre_buy,
               w.buy_ge_90, w.buy_75_90, w.buy_50_75, w.buy_25_50, w.buy_10_25, w.buy_05_10, w.buy_lt_05,
               w.fills, w.last_fill - w.first_fill as span_s
        from '{COND}' w
        join flags f on f.proxy_wallet = w.proxy_wallet
        where w.status = 'resolved'
    """).fetchdf()
    log(f"condition rows {len(cond):,}")

    def pack(sub: pd.DataFrame) -> dict:
        buy = float(sub.buy.sum())
        return {
            "n_wallets": int(sub.proxy_wallet.nunique()),
            "buy": buy,
            "sell": float(sub.sell.sum()),
            "pnl": float(sub.pnl.sum()),
            "fee": float(sub.taker_fee.sum()),
            "bp": float(sub.pnl.sum() / buy * 1e4) if buy else None,
            "maker_share": float(sub.maker_buy.sum() / buy) if buy else None,
            "pre_share": float(sub.pre_buy.sum() / buy) if buy else None,
            "ge90_share": float(sub.buy_ge_90.sum() / buy) if buy else None,
            "sell_over_buy": float(sub.sell.sum() / buy) if buy else None,
            "median_fill_span_hours": float((sub.groupby("proxy_wallet").span_s.median() / 3600).median()) if len(sub) else None,
            "conditions": int(len(sub)),
        }

    rows = []
    pieces = {
        "P001": cond.is_p001.eq(True),
        "L001": cond.is_l001.eq(True),
        "P002": cond.is_p002.eq(True),
        "other_27": cond.is_p5.eq(True) & ~cond.is_p001.eq(True),
        "other_26": cond.is_p5.eq(True) & ~cond.is_p001.eq(True) & ~cond.is_p002.eq(True),
        "persistent_18": cond.is_18.eq(True),
        "reversing_38": cond.is_38.eq(True),
        "symmetric_31": cond.is_31.eq(True),
        "other_29": cond.is_29.eq(True),
        "outside_105": cond.group191.eq("other_outside_105"),
        "all_191": cond.is_191.eq(True),
        "group_91": cond.is_91.eq(True),
    }
    for name, mask in pieces.items():
        sub = cond.loc[mask]
        for win, g in sub.groupby("win"):
            rec = pack(g)
            rec.update({"group": name, "period": win})
            rows.append(rec)
    pd.DataFrame(rows).to_csv(TABLES / "table_style_by_period.csv", index=False)

    fam = []
    for name, mask in pieces.items():
        sub = cond.loc[mask]
        for (win, family), g in sub.groupby(["win", "family"]):
            buy = float(g.buy.sum())
            fam.append({
                "group": name, "period": win, "family": family,
                "buy": buy, "pnl": float(g.pnl.sum()),
                "bp": float(g.pnl.sum() / buy * 1e4) if buy else None,
                "maker_share": float(g.maker_buy.sum() / buy) if buy else None,
                "fee": float(g.taker_fee.sum()),
            })
    pd.DataFrame(fam).to_csv(TABLES / "table_family_pnl.csv", index=False)

    comp = []
    for name in ("P001", "L001", "P002", "other_27", "other_26", "all_191", "reversing_38", "persistent_18"):
        sub = cond.loc[pieces[name]]
        for (win, sport), g in sub.groupby(["win", "sport"]):
            buy = float(g.buy.sum())
            if buy < 1000:
                continue
            comp.append({
                "group": name, "period": win, "sport": sport, "buy": buy,
                "pnl": float(g.pnl.sum()), "bp": float(g.pnl.sum() / buy * 1e4) if buy else None,
            })
    pd.DataFrame(comp).to_csv(TABLES / "table_competition_pnl.csv", index=False)

    log("token prices")
    tok = con.execute(f"""
        select f.group191, f.is_p001, f.is_l001, f.is_p002, f.is_p5, f.is_191, f.is_18, f.is_38,
               case when cast(strftime(to_timestamp(c.kickoff), '%Y-%m') as varchar) <= '2026-05' then 'early'
                    when cast(strftime(to_timestamp(c.kickoff), '%Y-%m') as varchar) <= '2026-07' then 'middle'
                    else 'late' end as win,
               w.buy_notional buy, w.sell_notional sell, w.buy_shares, w.sell_shares, w.taker_fee,
               case when w.token_id = s.token_0 then s.payout_0 when w.token_id = s.token_1 then s.payout_1 end payout
        from '{WTOK}' w
        join flags f on f.proxy_wallet = w.proxy_wallet
        join '{PCOND}' c on c.condition_id = w.condition_id
        join '{SETTLE}' s on s.condition_id = w.condition_id
        where s.status = 'resolved' and w.buy_notional >= 1 and w.buy_shares > 0
    """).fetchdf()
    con.close()
    tok = tok[tok.payout.notna()].copy()
    tok["pnl"] = tok.sell - tok.buy - tok.taker_fee.fillna(0) + (tok.buy_shares - tok.sell_shares) * tok.payout
    price = tok.buy / tok.buy_shares
    bands = [0, 0.05, 0.10, 0.20, 0.40, 0.60, 0.80, 0.90, 0.95, 0.98, 0.99, 0.995, 1.01]
    labels = ["<0.05", "0.05-0.10", "0.10-0.20", "0.20-0.40", "0.40-0.60", "0.60-0.80", "0.80-0.90", "0.90-0.95", "0.95-0.98", "0.98-0.99", "0.99-0.995", ">=0.995"]
    tok["band"] = pd.cut(price.clip(0, 1), bins=bands, labels=labels, right=False)
    tok_pieces = {
        "P001": tok.is_p001.eq(True),
        "L001": tok.is_l001.eq(True),
        "P002": tok.is_p002.eq(True),
        "other_26": tok.is_p5.eq(True) & ~tok.is_p001.eq(True) & ~tok.is_p002.eq(True),
        "persistent_18": tok.is_18.eq(True),
        "reversing_38": tok.is_38.eq(True),
        "all_191": tok.is_191.eq(True),
    }
    brows = []
    for name, mask in tok_pieces.items():
        sub = tok.loc[mask]
        for (win, band), g in sub.groupby(["win", "band"], observed=True):
            buy = float(g.buy.sum())
            brows.append({
                "group": name, "period": win, "band": str(band),
                "buy": buy, "pnl": float(g.pnl.sum()),
                "bp": float(g.pnl.sum() / buy * 1e4) if buy else None,
                "fee": float(g.taker_fee.sum()),
            })
    pd.DataFrame(brows).to_csv(TABLES / "table_price_pnl.csv", index=False)
    log("style done")


if __name__ == "__main__":
    main()
