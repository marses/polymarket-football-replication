"""Paths for the census closeout. Reads earlier outputs. Writes only here."""
from pathlib import Path

def _repo_root() -> Path:
    here = Path(__file__).resolve()
    for candidate in [here, *here.parents]:
        if (candidate / "REPLICATION_ROOT").exists():
            return candidate
    raise RuntimeError("REPLICATION_ROOT marker not found")


ROOT = _repo_root()
OUT = ROOT / "output/paper/portfolio_census_closeout"
DATA = OUT / "data"
TABLES = OUT / "tables"
FIGURES = OUT / "figures"
WC = ROOT / "data/raw/population_2026/wc_deep"
SIX = ROOT / "output/paper/full_world_cup_portfolios"
FLAGS = ROOT / "output/paper/final_empirical_closeout/data/wallet_flags.parquet"
SUMMARY = ROOT / "output/tables_v2/population_wallet_summary.parquet"
COND = ROOT / "output/tables_v2/population_wallet_condition.parquet"

FULL_TIME = {
    "moneyline", "totals", "spreads", "both_teams_to_score",
    "soccer_team_totals", "soccer_exact_score",
}
HALF = {
    "soccer_halftime_result", "soccer_second_half_result",
    "first_half_totals", "second_half_totals",
    "both_teams_to_score_first_half", "both_teams_to_score_second_half",
    "soccer_first_half_team_totals", "soccer_second_half_team_totals",
}
OFF = {"soccer_extra_time", "soccer_penalty_shootout", "soccer_team_to_advance"}
ORDER = ["P001", "P002", "L001", "A153", "A077", "A059"]


def ensure() -> None:
    for path in (DATA, TABLES, FIGURES, OUT / "src"):
        path.mkdir(parents=True, exist_ok=True)
