"""Paths for the full World Cup portfolio reconstruction. Reads frozen inputs. Writes only here."""
from __future__ import annotations

import json
from pathlib import Path

def _repo_root() -> Path:
    here = Path(__file__).resolve()
    for candidate in [here, *here.parents]:
        if (candidate / "REPLICATION_ROOT").exists():
            return candidate
    raise RuntimeError("REPLICATION_ROOT marker not found")


ROOT = _repo_root()
OUT = ROOT / "output/paper/full_world_cup_portfolios"
DATA = OUT / "data"
TABLES = OUT / "tables"
FIGURES = OUT / "figures"
SRC = OUT / "src"
WC = ROOT / "data/raw/population_2026/wc_deep"
WC_ML = ROOT / "data/raw/wc"
BTTS = ROOT / "data/raw/population_2026_v2/fills"
PRIOR = ROOT / "output/paper/targeted_strategy_sprint"
PRIOR_TWENTY = PRIOR / "stage1_account_selection.json"

FULL_TIME = {
    "moneyline",
    "totals",
    "spreads",
    "both_teams_to_score",
    "soccer_team_totals",
    "soccer_exact_score",
}
HALF = {
    "soccer_halftime_result",
    "soccer_second_half_result",
    "first_half_totals",
    "second_half_totals",
    "both_teams_to_score_first_half",
    "both_teams_to_score_second_half",
    "soccer_first_half_team_totals",
    "soccer_second_half_team_totals",
}
OFF_GRID = {
    "soccer_extra_time",
    "soccer_penalty_shootout",
    "soccer_team_to_advance",
}
ACCOUNTS = ("P001", "P002", "L001", "A153", "A077", "A059")


def ensure() -> None:
    for path in (DATA, TABLES, FIGURES, SRC):
        path.mkdir(parents=True, exist_ok=True)


def write_json(path: Path, obj: dict) -> None:
    path.write_text(json.dumps(obj, indent=2, default=str) + "\n")
