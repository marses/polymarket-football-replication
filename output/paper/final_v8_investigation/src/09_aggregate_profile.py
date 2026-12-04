"""Collapse the wallet-level timing and price scan to the defined groups."""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import DATA, FLAGS, TABLES  # noqa: E402

GROUPS = {
    "P001": "is_p001",
    "L001": "is_l001",
    "P002": "is_p002",
    "other_27": None,
    "persistent_18": "is_18",
    "symmetric_31": "is_31",
    "reversing_38": "is_38",
    "other_29": "is_29",
    "outside_105": None,
    "group_91": "is_91",
    "all_191": "is_191",
}


def main() -> None:
    flags = pd.read_parquet(FLAGS)
    prof = pd.read_parquet(DATA / "wallet_timing_price.parquet")
    prof = prof.merge(flags, on="proxy_wallet", how="left")
    rows_t, rows_p = [], []
    masks = {
        "P001": prof.is_p001.eq(True),
        "L001": prof.is_l001.eq(True),
        "P002": prof.is_p002.eq(True),
        "other_27": prof.is_p5.eq(True) & prof.is_p001.eq(False),
        "persistent_18": prof.is_18.eq(True),
        "symmetric_31": prof.is_31.eq(True),
        "reversing_38": prof.is_38.eq(True),
        "other_29": prof.is_29.eq(True),
        "outside_105": prof.group191.eq("other_outside_105"),
        "group_91": prof.is_91.eq(True),
        "all_191": prof.is_191.eq(True),
    }
    for name, mask in masks.items():
        sub = prof.loc[mask]
        buy = sub.buy.sum()
        for bucket, g in sub.groupby("bucket"):
            b = g.buy.sum()
            rows_t.append({
                "group": name, "bucket": bucket, "buy": float(b),
                "share": float(b / buy) if buy else None,
                "maker_share": float(g.maker_buy.sum() / b) if b else None,
                "fills": int(g.fills.sum()),
            })
        for band, g in sub.groupby("band"):
            b = g.buy.sum()
            rows_p.append({
                "group": name, "band": band, "buy": float(b),
                "share": float(b / buy) if buy else None,
                "fills": int(g.fills.sum()),
                "fill_share": float(g.fills.sum() / sub.fills.sum()) if sub.fills.sum() else None,
            })
    pd.DataFrame(rows_t).to_csv(TABLES / "table_timing.csv", index=False)
    pd.DataFrame(rows_p).to_csv(TABLES / "table_price_bands.csv", index=False)
    print("aggregated", flush=True)


if __name__ == "__main__":
    main()
