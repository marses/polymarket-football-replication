"""Two thousand common-fixture draws with P001 and L001 removed.

The 20,000-draw results with P001, and with P001 removed, are already in the v8
investigation and are not repeated. L001 traded enough fixtures to sit in the
eligible set through the 150-fixture line, and L001's autumn drop-three profit
is negative, so L001 is not an observed survivor. This run asks whether
removing that wallet from the null changes the joint tail.
"""
from __future__ import annotations

import importlib.util
import json
import sys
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

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import DATA, TABLES  # noqa: E402

LUCK_PATH = _repo_root() / "output/paper/final_empirical_closeout/src/03_luck.py"
FLAGS = _repo_root() / "output/paper/final_empirical_closeout/data/wallet_flags.parquet"
SEED = 20261105
REPS = 2000


def main() -> None:
    DATA.mkdir(parents=True, exist_ok=True)
    TABLES.mkdir(parents=True, exist_ok=True)
    close_src = str(_repo_root() / "output/paper/final_empirical_closeout/src")
    sys.modules.pop("common", None)
    sys.path.insert(0, close_src)
    spec = importlib.util.spec_from_file_location("closeout_luck", LUCK_PATH)
    luck = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(luck)
    con = duckdb.connect()
    con.execute("set memory_limit='6GB'")
    con.execute("set threads=4")
    panel = luck.load_panel(con)
    con.close()
    flags = pd.read_parquet(FLAGS, columns=["proxy_wallet", "is_p001", "is_l001"])
    drop = set(flags.loc[flags.is_p001.eq(True) | flags.is_l001.eq(True), "proxy_wallet"])
    kept = panel.loc[~panel.proxy_wallet.isin(drop)].copy()
    print(f"panel {panel.proxy_wallet.nunique()} kept {kept.proxy_wallet.nunique()} reps {REPS}", flush=True)
    rng = np.random.default_rng(SEED)
    wallets, eligible, early, late = luck.build(kept)
    obs = luck.observed(early, late, eligible)
    elig_n = eligible.sum(axis=1)
    ep, lp = luck.prepare_side(early, None), luck.prepare_side(late, None)
    sims = luck.run(rng, ep, lp, eligible, REPS, len(wallets))
    rows, joint, _ = luck.summarise(obs, sims, elig_n)
    for row in rows:
        row["sample"] = "ex_p001_l001"
        row["seed"] = SEED
        row["reps"] = REPS
    joint["sample"] = "ex_p001_l001"
    joint["seed_used"] = SEED
    joint["reps"] = REPS
    joint["note"] = "L001 is eligible at floors up to 150 fixtures and is not a drop-three survivor. P001 is a survivor. Both are removed from the panel before the draws."
    pd.DataFrame(rows).to_csv(TABLES / "table_common_fixture_ex_both_2000.csv", index=False)
    (DATA / "joint_ex_both_2000.json").write_text(json.dumps(joint, indent=2))
    print("joint", round(joint["share_at_least_observed"], 5), "obs", round(joint["observed"], 3), flush=True)
    print("exclude both done", flush=True)


if __name__ == "__main__":
    main()
