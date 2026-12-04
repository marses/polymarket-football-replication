"""Stable-average benchmark on the final persistence pipeline.

Same panel, eligibility, drop-three rule, floors and joint statistic as
output/paper/final_empirical_closeout/src/03_luck.py and the 20,000-draw
zero-average run. The redraw is the earlier stable-average model: each
wallet's own fixture profits are permuted and split back into the observed
spring and autumn lengths, so the wallet's mean is kept exactly. Wallets are
permuted independently. Generator seed 20261105, 20,000 draws, a fresh
stream rather than a continuation of the zero-average stream.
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

ROOT = _repo_root()
LUCK_PATH = ROOT / "output/paper/final_empirical_closeout/src/03_luck.py"
OUT = ROOT / "output/paper/manuscript_v13/data"
SEED = 20261105
REPS = 20000
CHUNK = 2500
EXPECTED = {
    10: 268, 20: 106, 50: 58, 100: 28, 150: 15,
    200: 11, 250: 10, 300: 9, 350: 7, 400: 6, 500: 4,
}


def log(msg: str) -> None:
    print(msg, flush=True)


def load_luck():
    spec = importlib.util.spec_from_file_location("closeout_luck", LUCK_PATH)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def lists_by_wallet(frame: pd.DataFrame, n_wallets: int) -> list[np.ndarray | None]:
    out: list[np.ndarray | None] = [None] * n_wallets
    for wi, pnl in frame.groupby("wi", sort=False)["pnl"]:
        out[int(wi)] = pnl.to_numpy(dtype=np.float64, copy=True)
    return out


def drop3_positive(mat: np.ndarray) -> np.ndarray:
    """True when profit after removing the three largest fixtures is positive."""
    reps, n = mat.shape
    if n <= 3:
        return np.zeros(reps, dtype=bool)
    top = np.partition(mat, n - 3, axis=1)[:, -3:].sum(axis=1)
    return mat.sum(axis=1) - top > 0


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    luck = load_luck()
    con = duckdb.connect()
    con.execute("set memory_limit='6GB'")
    con.execute("set threads=4")
    log("loading panel")
    panel = luck.load_panel(con)
    con.close()
    wallets, eligible, early, late = luck.build(panel)
    n_wallets = len(wallets)
    obs = luck.observed(early, late, eligible)
    log("observed " + " ".join(f"{int(k)}:{int(v)}" for k, v in zip(luck.FLOORS, obs)))
    for k, v in zip(luck.FLOORS, obs):
        if EXPECTED[int(k)] != int(v):
            raise SystemExit(f"observed at {int(k)} is {int(v)}, expected {EXPECTED[int(k)]}")
    early_pnl = lists_by_wallet(early, n_wallets)
    late_pnl = lists_by_wallet(late, n_wallets)
    lengths = []
    for e, l in zip(early_pnl, late_pnl):
        if e is not None and l is not None:
            lengths.append(e.size + l.size)
    log(f"wallets {n_wallets} with both windows {len(lengths)} max fixtures {max(lengths)}")

    counts = np.zeros((REPS, len(luck.FLOORS)), dtype=np.int32)
    rng = np.random.default_rng(SEED)
    done = 0
    for i, (e, l) in enumerate(zip(early_pnl, late_pnl)):
        if e is None or l is None:
            continue
        floors = np.flatnonzero(eligible[:, i])
        if floors.size == 0:
            continue
        pooled = np.concatenate([e, l])
        ne = e.size
        n = pooled.size
        passed = np.empty(REPS, dtype=bool)
        for start in range(0, REPS, CHUNK):
            stop = min(start + CHUNK, REPS)
            m = stop - start
            order = np.argsort(rng.random((m, n)), axis=1)
            shuffled = pooled[order]
            passed[start:stop] = drop3_positive(shuffled[:, :ne]) & drop3_positive(shuffled[:, ne:])
        if passed.any():
            counts[:, floors] += passed.astype(np.int32)[:, None]
        done += 1
        if done % 250 == 0:
            log(f"wallets {done}")
    elig_n = eligible.sum(axis=1)
    rows, joint, _ = luck.summarise(obs, counts, elig_n)
    joint["seed"] = SEED
    joint["model"] = "stable_average_independent_permutation"
    joint["stream"] = "fresh generator, not a continuation of the zero-average draws"
    for row in rows:
        row["model"] = "stable_average"
        row["seed"] = SEED
    pd.DataFrame(rows).to_csv(OUT / "stable_average_20000.csv", index=False)
    (OUT / "stable_average_joint.json").write_text(json.dumps(joint, indent=2))
    frame = pd.DataFrame(counts, columns=[f"k{int(k)}" for k in luck.FLOORS])
    frame.to_parquet(OUT / "stable_average_counts_20000.parquet", index=False)
    log(json.dumps(joint, indent=2))
    log(pd.DataFrame(rows)[
        ["min_fixtures", "eligible", "observed", "sim_mean", "sim_p2_5", "sim_p97_5", "share_at_least_observed"]
    ].to_string(index=False))


if __name__ == "__main__":
    main()
