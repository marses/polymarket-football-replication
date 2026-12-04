"""Paths for the v8 investigation. Reads earlier outputs. Writes nothing."""
from pathlib import Path

def _repo_root() -> Path:
    here = Path(__file__).resolve()
    for candidate in [here, *here.parents]:
        if (candidate / "REPLICATION_ROOT").exists():
            return candidate
    raise RuntimeError("REPLICATION_ROOT marker not found")


ROOT = _repo_root()
OUT = ROOT / "output/paper/final_v8_investigation"
DATA, TABLES, FIGS, DIAG = OUT / "data", OUT / "tables", OUT / "figures", OUT / "diagnostics"
CLOSE = ROOT / "output/paper/final_empirical_closeout"
KW = ROOT / "output/paper/persistence_scale/data/k_wallets.parquet"
FX = ROOT / "output/tables_v2/population_wallet_fixture.parquet"
SM = ROOT / "output/tables_v2/population_wallet_summary.parquet"
COND = ROOT / "output/tables_v2/population_conditions.parquet"
WCND = ROOT / "output/tables_v2/population_wallet_condition.parquet"
WTOK = ROOT / "output/tables_v2/population_wallet_token.parquet"
SETTLE = ROOT / "data/raw/population_2026/settlement.parquet"
FEAT = ROOT / "output/phase2a/phase2a_wallet_features.parquet"
FLAGS = CLOSE / "data/wallet_flags.parquet"
MINUTE = CLOSE / "data/minute_fills.parquet"
BROAD = str(ROOT / "data/raw/population_2026_v2/fills/*.parquet")
WC = str(ROOT / "data/raw/wc/*.parquet")
