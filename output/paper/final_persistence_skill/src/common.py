"""Paths for the persistence and skill investigation. Reads earlier outputs. Writes only here."""
from pathlib import Path

def _repo_root() -> Path:
    here = Path(__file__).resolve()
    for candidate in [here, *here.parents]:
        if (candidate / "REPLICATION_ROOT").exists():
            return candidate
    raise RuntimeError("REPLICATION_ROOT marker not found")


ROOT = _repo_root()
OUT = ROOT / "output/paper/final_persistence_skill"
DATA, TABLES, FIGS, DIAG = OUT / "data", OUT / "tables", OUT / "figures", OUT / "diagnostics"
V8 = ROOT / "output/paper/final_v8_investigation"
CLOSE = ROOT / "output/paper/final_empirical_closeout"
INV = ROOT / "output/paper/final_empirical_investigation"
KW = ROOT / "output/paper/persistence_scale/data/k_wallets.parquet"
FLAGS = CLOSE / "data/wallet_flags.parquet"
COND = ROOT / "output/tables_v2/population_wallet_condition.parquet"
WTOK = ROOT / "output/tables_v2/population_wallet_token.parquet"
PCOND = ROOT / "output/tables_v2/population_conditions.parquet"
SETTLE = ROOT / "data/raw/population_2026/settlement.parquet"
CAP = CLOSE / "data/capital_wallets_event.parquet"
SEED = 20261105
