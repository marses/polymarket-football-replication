"""Wait for the corrected refetch, then rebuild and report. Does not start a second downloader while one is running."""

from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

def _repo_root() -> Path:
    here = Path(__file__).resolve()
    for candidate in [here, *here.parents]:
        if (candidate / "REPLICATION_ROOT").exists():
            return candidate
    raise RuntimeError("REPLICATION_ROOT marker not found")


ROOT = _repo_root()
DEST = ROOT / "data" / "raw" / "population_2026_v2" / "fills"
PY = sys.executable
EXPECTED = 9817


def log(msg: str) -> None:
    print(msg, flush=True)


def downloader_alive() -> bool:
    found = subprocess.run(["pgrep", "-f", "population_fills_v2.py"], capture_output=True, text=True)
    return bool(found.stdout.strip())


def main() -> None:
    restarts = 0
    while True:
        n = len(list(DEST.glob("*.done.json")))
        alive = downloader_alive()
        log(f"markers {n}/{EXPECTED} downloader_alive {alive}")
        if n >= EXPECTED and not alive:
            break
        if not alive and n < EXPECTED:
            restarts += 1
            if restarts > 4:
                raise SystemExit(f"downloader stopped at {n}")
            log("restarting corrected refetch")
            subprocess.run([PY, str(ROOT / "src" / "population_fills_v2.py")], check=True)
            continue
        time.sleep(60)
    log("refetch complete, building tables")
    subprocess.run([PY, str(ROOT / "src" / "population_build_v2.py")], check=True)
    log("pipeline done")


if __name__ == "__main__":
    main()
