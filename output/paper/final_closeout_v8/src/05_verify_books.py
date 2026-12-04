"""Verify the World Cup high-price book and the cheap-contract pair on corrected data.

Writes only under final_closeout_v8. Does not change earlier audits.
"""
from __future__ import annotations

import json
from datetime import datetime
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
OUT = ROOT / "output/paper/final_closeout_v8/data"
SCORES = ROOT / "data/raw/population_2026/wc_deep/score_states.jsonl"
WC = str(ROOT / "data/raw/wc/*.parquet")
COND = ROOT / "output/tables_v2/population_conditions.parquet"
SETTLE = ROOT / "data/raw/population_2026/settlement.parquet"
WTOK = ROOT / "output/tables_v2/population_wallet_token.parquet"
FLAGS = ROOT / "output/paper/final_empirical_closeout/data/wallet_flags.parquet"
SUMMARY = ROOT / "output/phase2b/phase2b_wallet_wc_summary.parquet"


def parse_ts(value):
    if not value or not isinstance(value, str):
        return None
    value = value.replace(" ", "T")
    if value.endswith("Z"):
        value = value[:-1] + "+00:00"
    if "+" not in value[10:] and value[-1].isdigit():
        value = value + "+00:00"
    try:
        return int(datetime.fromisoformat(value).timestamp())
    except ValueError:
        return None


def state_of(ts, kick, fin, close):
    if kick is None or ts is None or (isinstance(kick, float) and np.isnan(kick)):
        return "unknown"
    if ts < kick:
        return "before_kickoff"
    if fin is None or (isinstance(fin, float) and np.isnan(fin)):
        return "unknown"
    if ts < fin:
        return "in_play"
    if close is not None and not (isinstance(close, float) and np.isnan(close)) and ts >= close:
        return "after_close"
    return "after_platform_finish"


def high_price() -> dict:
    wallets = pd.read_parquet(SUMMARY)
    ids = wallets.loc[
        (wallets.cohort == "robust_winner_maker") & (wallets.cluster == "high_price"),
        "proxy_wallet",
    ]
    clock_rows = []
    with SCORES.open() as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            money = row.get("events", {}).get("moneyline", {})
            clock_rows.append({
                "fixture_id": row["fixture"],
                "kickoff_ts": parse_ts(money.get("start_time")),
                "finished_ts": parse_ts(money.get("finished")),
                "closed_ts": parse_ts(money.get("closed_time")),
            })
    clock = pd.DataFrame(clock_rows)
    con = duckdb.connect()
    con.execute("set memory_limit='6GB'")
    con.register("ids", ids.to_frame())
    con.register("clock", clock)
    df = con.execute(f"""
        with raw as (
            select timestamp, proxy_wallet, condition_id, token_id, outcome_index, side,
                   price, size, is_taker, transaction_hash,
                   row_number() over (
                       partition by transaction_hash, proxy_wallet, condition_id, token_id,
                                    side, timestamp, round(price, 8), round(size, 8)
                       order by is_taker desc
                   ) rn
            from read_parquet('{WC}', union_by_name=true) f
            where proxy_wallet in (select proxy_wallet from ids)
              and side = 'BUY' and price >= 0.90 and outcome_index in (0, 1)
        )
        select r.timestamp, r.proxy_wallet, r.condition_id, r.outcome_index, r.price, r.size, r.is_taker,
               c.fixture_id, c.sport, c.fee_rate, c.fee_exponent, c.kickoff,
               k.finished_ts, k.closed_ts,
               case when r.outcome_index = 0 then s.payout_0 else s.payout_1 end payout
        from raw r
        join '{COND}' c on c.condition_id = r.condition_id
        left join clock k on k.fixture_id = c.fixture_id
        left join '{SETTLE}' s on s.condition_id = r.condition_id
        where r.rn = 1 and c.sport = 'fifwc' and s.status = 'resolved'
    """).fetchdf()
    fee = np.where(
        df.is_taker.fillna(False).to_numpy(),
        df["size"].to_numpy()
        * df.fee_rate.fillna(0).to_numpy()
        * df.price.to_numpy()
        * np.power(np.clip(1 - df.price.to_numpy(), 0, None), df.fee_exponent.fillna(1).to_numpy()),
        0.0,
    )
    df["notional"] = df.price * df["size"]
    df["margin"] = (df.payout - df.price) * df["size"] - fee
    df["state"] = [
        state_of(ts, kick, fin, close)
        for ts, kick, fin, close in zip(df.timestamp, df.kickoff, df.finished_ts, df.closed_ts)
    ]
    by = df.groupby("state").agg(buy=("notional", "sum"), margin=("margin", "sum"), fills=("notional", "size"))
    out = {
        "cohort": "twelve robust_winner_maker wallets in the high_price cluster",
        "n_wallets_defined": int(ids.nunique()),
        "n_wallets_with_a_fill": int(df.proxy_wallet.nunique()),
        "definition": "World Cup buy fills at price >= 0.90 on the corrected wc tape, one row per fill key. Margin is (payout - price) * size - taker fee. Sales are not netted, so this is not wallet profit.",
        "buy": float(df.notional.sum()),
        "margin": float(df.margin.sum()),
        "bp": float(df.margin.sum() / df.notional.sum() * 1e4) if len(df) else None,
        "by_state": {k: {"buy": float(v.buy), "margin": float(v.margin), "fills": int(v.fills)} for k, v in by.iterrows()},
        "published_buy": 65447084.0,
        "published_margin": 184434.0,
    }
    print(json.dumps(out, indent=2))
    return out


def cheap() -> dict:
    con = duckdb.connect()
    con.execute("set memory_limit='6GB'")
    flags = pd.read_parquet(FLAGS, columns=["proxy_wallet", "is_p001", "is_p002", "is_l001", "is_p5"])
    con.register("flags", flags)
    df = con.execute(f"""
        select w.proxy_wallet, w.condition_id, w.token_id,
               w.buy_notional buy, w.sell_notional sell, w.buy_shares, w.sell_shares, w.taker_fee,
               f.is_p001, f.is_p002, f.is_l001, f.is_p5,
               case when w.token_id = s.token_0 then s.payout_0
                    when w.token_id = s.token_1 then s.payout_1 end payout
        from '{WTOK}' w
        join flags f on f.proxy_wallet = w.proxy_wallet
        join '{SETTLE}' s on s.condition_id = w.condition_id
        where s.status = 'resolved' and w.buy_shares > 0
          and (f.is_p001 or f.is_p002 or f.is_l001 or f.is_p5)
    """).fetchdf()
    for c in ("is_p001", "is_p002", "is_l001", "is_p5"):
        df[c] = df[c].eq(True)
    df["vwap"] = df.buy / df.buy_shares
    df["net"] = df.buy_shares - df.sell_shares
    df["pnl"] = df.sell - df.buy - df.taker_fee.fillna(0) + df.net * df.payout
    df["cheap"] = df.vwap < 0.10

    def label(r):
        if r.is_p001:
            return "P001"
        if r.is_p002:
            return "P002"
        if r.is_l001:
            return "L001"
        if r.is_p5:
            return "other_26"
        return "other"

    df["who"] = df.apply(label, axis=1)
    # other_26 excludes the named three; is_p5 includes them, and label already peeled them off.
    rows = {}
    for who, g in df.groupby("who"):
        if who == "other":
            continue
        cheap_g = g[g.cheap]
        # opposite outcome in the same condition
        both = g.groupby(["proxy_wallet", "condition_id"]).token_id.transform("nunique") >= 2
        cheap_both = cheap_g[both.loc[cheap_g.index]]
        # pair within condition
        matched_shares = 0.0
        pair_cost = 0.0
        cheap_leg_cost = 0.0
        worst_with = 0.0
        worst_without = 0.0
        standalone = float(cheap_g.pnl.sum())
        for (_, _), cg in g.groupby(["proxy_wallet", "condition_id"]):
            if len(cg) < 2 or not cg.cheap.any():
                continue
            ch = cg[cg.cheap]
            ot = cg[~cg.cheap]
            if ot.empty:
                # both tokens cheap, or the other failed the cut. Pair the two cheapest nets if two rows.
                if len(cg) < 2:
                    continue
                ot = cg.loc[[cg.vwap.idxmax()]]
                ch = cg.drop(index=ot.index)
            q_c = float(ch.buy_shares.sum())
            q_o = float(ot.buy_shares.sum())
            m = min(q_c, q_o)
            if m <= 0:
                continue
            px_c = float(ch.buy.sum() / ch.buy_shares.sum())
            px_o = float(ot.buy.sum() / ot.buy_shares.sum())
            matched_shares += m
            pair_cost += m * (px_c + px_o)
            cheap_leg_cost += m * px_c
            net_c = float(ch.net.sum())
            net_o = float(ot.net.sum())
            m_net = min(max(net_c, 0.0), max(net_o, 0.0))
            worst_with += m_net
            # without the cheap token the condition has one side, so its worst settlement receipt is 0
            worst_without += 0.0
        rows[who] = {
            "cheap_buy": float(cheap_g.buy.sum()),
            "cheap_buy_where_other_outcome_bought": float(cheap_both.buy.sum()) if len(cheap_both) else 0.0,
            "standalone_pnl": standalone,
            "cheap_shares": float(cheap_g.buy_shares.sum()),
            "matched_shares": matched_shares,
            "acquisition_cost_of_matched_pairs": pair_cost,
            "cheap_leg_of_that_cost": cheap_leg_cost,
            "locked_surplus_before_fees": matched_shares - pair_cost,
            "worst_settlement_receipt_with_cheap_leg": worst_with,
            "worst_settlement_receipt_without_cheap_leg": worst_without,
            "improvement_in_worst_receipt": worst_with - worst_without,
            "note": "Matched shares are the overlap of purchased quantities. The worst receipt is the smaller remaining net quantity, in dollars, because one of the two tokens pays. Removing the cheap token leaves a one-sided condition whose worst receipt is zero. Neither figure is extra cash profit. Cash profit is the standalone column plus the rest of the book.",
        }
    print(json.dumps(rows, indent=2))
    return rows


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    doc = {"high_price": high_price(), "cheap": cheap()}
    (OUT / "high_price_and_cheap.json").write_text(json.dumps(doc, indent=2))
    print("written")


if __name__ == "__main__":
    main()
