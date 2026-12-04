"""Longer common-fixture draws. The simulator is the close-out code, imported and not edited.

Primary specification: twenty thousand draws, seed 20261105, with P001 and again
without P001. The joint statistic is the close-out definition,

    T = sum_k N_k / sqrt(E_k),

where E_k is the number of wallets that traded at least k fixtures in each
club window. Calendar restrictions stay at five hundred draws. They cannot
move a spring match into the autumn, so they are a sensitivity, not a second
primary test.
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

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common import DATA, TABLES  # noqa: E402

LUCK_PATH = _repo_root() / "output/paper/final_empirical_closeout/src/03_luck.py"
FLAGS = _repo_root() / "output/paper/final_empirical_closeout/data/wallet_flags.parquet"
SEED = 20261105
REPS = 20000
SENS = 500


def load_luck():
    spec = importlib.util.spec_from_file_location("closeout_luck", LUCK_PATH)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def one_sample(luck, panel, rng, reps, label):
    wallets, eligible, early, late = luck.build(panel)
    early = early.copy()
    late = late.copy()
    obs = luck.observed(early, late, eligible)
    elig_n = eligible.sum(axis=1)
    ep, lp = luck.prepare_side(early, None), luck.prepare_side(late, None)
    sims = luck.run(rng, ep, lp, eligible, reps, len(wallets))
    rows, joint, _ = luck.summarise(obs, sims, elig_n)
    for row in rows:
        row["sample"] = label
        row["stratum"] = "within_window"
        row["seed"] = SEED
    joint["sample"] = label
    joint["seed_used"] = SEED
    joint["note"] = "E_k is the eligible wallet count at floor k, the close-out definition, not the simulation mean."
    counts = pd.DataFrame(sims, columns=[f"k{int(k)}" for k in luck.FLOORS])
    counts.insert(0, "sample", label)
    print(label, "joint", round(joint["share_at_least_observed"], 5),
          "studentised", round(joint["studentised_max_share"], 5), flush=True)
    return rows, joint, counts


def main() -> None:
    DATA.mkdir(parents=True, exist_ok=True)
    TABLES.mkdir(parents=True, exist_ok=True)
    luck = load_luck()
    con = duckdb.connect()
    con.execute("set memory_limit='6GB'")
    con.execute("set threads=4")
    panel = luck.load_panel(con)
    con.close()
    flags = pd.read_parquet(FLAGS, columns=["proxy_wallet", "is_p001"])
    p001 = flags.loc[flags.is_p001, "proxy_wallet"].iloc[0]
    rng = np.random.default_rng(SEED)
    rows, joint, counts = one_sample(luck, panel, rng, REPS, "with_p001")
    rows_x, joint_x, counts_x = one_sample(luck, panel[panel.proxy_wallet != p001], rng, REPS, "without_p001")
    pd.DataFrame(rows + rows_x).to_csv(TABLES / "table_common_fixture_20000.csv", index=False)
    (DATA / "joint_20000.json").write_text(json.dumps({"with_p001": joint, "without_p001": joint_x}, indent=2))
    pd.concat([counts, counts_x], ignore_index=True).to_parquet(DATA / "frontier_counts_20000.parquet", index=False)
    # Calendar sensitivities on the full sample. A sport-month draw exchanges
    # fixtures only inside the same competition and month.
    wallets, eligible, early, late = luck.build(panel)
    early = early.copy()
    late = late.copy()
    early["sport_month"] = early.sport.astype(str) + "|" + early.kmonth.astype(str)
    late["sport_month"] = late.sport.astype(str) + "|" + late.kmonth.astype(str)
    obs = luck.observed(early, late, eligible)
    elig_n = eligible.sum(axis=1)
    sens_rows = []
    for stratum in ("sport", "sport_month"):
        ep, lp = luck.prepare_side(early, stratum), luck.prepare_side(late, stratum)
        sims = luck.run(rng, ep, lp, eligible, SENS, len(wallets))
        rows_s, joint_s, _ = luck.summarise(obs, sims, elig_n)
        for row in rows_s:
            row["sample"] = "with_p001"
            row["stratum"] = stratum
            row["seed"] = SEED
        joint_s["stratum"] = stratum
        joint_s["seed_used"] = SEED
        sens_rows.extend(rows_s)
        (DATA / f"joint_calendar_{stratum}.json").write_text(json.dumps(joint_s, indent=2))
        print(stratum, "joint", round(joint_s["share_at_least_observed"], 5), flush=True)
    pd.DataFrame(sens_rows).to_csv(TABLES / "table_common_fixture_calendar.csv", index=False)
    print("sims done", flush=True)


if __name__ == "__main__":
    main()
