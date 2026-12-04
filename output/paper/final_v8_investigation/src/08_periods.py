"""Three-period group table from the wallet panel and the membership flags.

No new screen. The groups are the ones already defined.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import FLAGS, KW, TABLES  # noqa: E402


def main() -> None:
    TABLES.mkdir(parents=True, exist_ok=True)
    k = pd.read_parquet(KW)
    flags = pd.read_parquet(FLAGS)
    for c in k.columns:
        if c != "proxy_wallet":
            k[c] = pd.to_numeric(k[c], errors="coerce")
    m = k.merge(flags, on="proxy_wallet", how="left")
    def on(col):
        return m[col].eq(True)

    groups = {
        "population_in_panel": pd.Series(True, index=m.index),
        "all_191": on("is_191"),
        "P001": on("is_p001"),
        "L001": on("is_l001"),
        "other_189": on("is_191") & ~on("is_p001") & ~on("is_l001"),
        "strict_28": on("is_p5"),
        "other_27": on("is_p5") & ~on("is_p001"),
        "group_91": on("is_91"),
        "persistent_18": on("is_18"),
        "symmetric_31": on("is_31"),
        "other_29": on("is_29"),
        "outside_105": m.group191.eq("other_outside_105"),
        "reversing_38": on("is_38"),
    }
    rows = []
    for name, mask in groups.items():
        sub = m.loc[mask]
        rec = {"group": name, "wallets_in_panel": int(len(sub))}
        for period in ("early", "middle", "late"):
            pnl = sub[f"{period}_pnl"].fillna(0)
            buy = sub[f"{period}_buy"].fillna(0)
            active = sub[f"{period}_fixtures"].fillna(0) > 0
            rec[f"{period}_wallets"] = int(active.sum())
            rec[f"{period}_buy"] = float(buy.sum())
            rec[f"{period}_pnl"] = float(pnl.sum())
            rec[f"{period}_bp"] = float(pnl.sum() / buy.sum() * 1e4) if buy.sum() else None
            rec[f"{period}_positive"] = int(((pnl > 0) & active).sum())
            rec[f"{period}_median"] = float(pnl[active].median()) if active.any() else None
        rec["season_pnl"] = float(sub.season_pnl.fillna(0).sum()) if "season_pnl" in sub.columns else None
        rows.append(rec)
    other = groups["other_189"]
    got = float(m.loc[other, "season_pnl"].fillna(0).sum())
    if int(other.sum()) != 189 or abs(got + 3_977_882.75) > 5:
        raise SystemExit(f"other_189 check failed n={int(other.sum())} pnl={got}")
    pd.DataFrame(rows).to_csv(TABLES / "table_three_periods.csv", index=False)
    print("three periods written", len(k), flush=True)


if __name__ == "__main__":
    main()
