"""Paths and labels for the close-out. Reads frozen tables. Writes nothing."""
from pathlib import Path

def _repo_root() -> Path:
    here = Path(__file__).resolve()
    for candidate in [here, *here.parents]:
        if (candidate / "REPLICATION_ROOT").exists():
            return candidate
    raise RuntimeError("REPLICATION_ROOT marker not found")


ROOT = _repo_root()
OUT = ROOT / "output/paper/final_empirical_closeout"
DATA, TABLES, FIGS, DIAG = OUT / "data", OUT / "tables", OUT / "figures", OUT / "diagnostics"

KW = ROOT / "output/paper/persistence_scale/data/k_wallets.parquet"
FX = ROOT / "output/tables_v2/population_wallet_fixture.parquet"
SM = ROOT / "output/tables_v2/population_wallet_summary.parquet"
COND = ROOT / "output/tables_v2/population_conditions.parquet"
WCND = ROOT / "output/tables_v2/population_wallet_condition.parquet"
WTOK = ROOT / "output/tables_v2/population_wallet_token.parquet"
MEM = ROOT / "output/phase2a/phase2a_cohort_membership.parquet"
FEAT = ROOT / "output/phase2a/phase2a_wallet_features.parquet"
REB = ROOT / "output/v2/_cache/rebate_wallet_fixture.parquet"
WCM = ROOT / "data/processed/wc_markets.parquet"
BROAD = str(ROOT / "data/raw/population_2026_v2/fills/*.parquet")
WC_FILLS = str(ROOT / "data/raw/wc/*.parquet")
