"""Shared helpers for the version-2 analyses.

Nothing here writes into any pre-existing directory. Inputs are read-only.
Outputs go to output/v2/<analysis>/.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

def _repo_root() -> Path:
    here = Path(__file__).resolve()
    for candidate in [here, *here.parents]:
        if (candidate / "REPLICATION_ROOT").exists():
            return candidate
    raise RuntimeError("REPLICATION_ROOT marker not found")


os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")

import duckdb

ROOT = _repo_root()
T2 = ROOT / "output" / "tables_v2"
P2A = ROOT / "output" / "phase2a"
P2B = ROOT / "output" / "phase2b"
P2C = ROOT / "output" / "phase2c"
OUT = ROOT / "output" / "v2"

EARLY = ("2026-01", "2026-05")
MIDDLE = ("2026-06", "2026-07")
LATE = ("2026-08", "2026-10")


def out_dir(name: str) -> Path:
    d = OUT / name
    d.mkdir(parents=True, exist_ok=True)
    return d


def connect(memory: str = "20GB", threads: int = 8) -> duckdb.DuckDBPyConnection:
    con = duckdb.connect()
    con.execute(f"set threads={threads}")
    con.execute(f"set memory_limit='{memory}'")
    tmp = ROOT / "tmp" / "duck"
    tmp.mkdir(parents=True, exist_ok=True)
    con.execute(f"set temp_directory='{tmp}'")
    return con


def log(msg: str) -> None:
    print(msg, flush=True)


def dump(obj, path: Path) -> None:
    path.write_text(json.dumps(obj, indent=2, default=str))
