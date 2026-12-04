"""Regulation-score payoff of one full-time contract. Other horizons return None."""
from __future__ import annotations

import re

import numpy as np

from common import FULL_TIME

GRID = 21


def norm(text: str) -> str:
    text = (text or "").lower().replace("-", " ").replace("&", " and ")
    text = text.replace(" and ", " ")
    return " ".join(text.split())


def line_of(market: dict) -> float | None:
    match = re.search(r"(-?\d+\.5)", f"{market.get('group') or ''} {market.get('question') or ''}")
    return float(match.group(1)) if match else None


def parse_exact(group: str, home: str, away: str) -> tuple[int, int] | None:
    match = re.match(r"^(?P<left>.+) (?P<lg>\d+) - (?P<rg>\d+) (?P<right>.+)$", (group or "").strip())
    if not match:
        return None
    left, right = match.group("left"), match.group("right")
    lg, rg = int(match.group("lg")), int(match.group("rg"))
    if norm(left) == norm(home) or norm(home).startswith(norm(left)) or norm(left).startswith(norm(home)):
        return lg, rg
    if norm(left) == norm(away) or norm(away).startswith(norm(left)) or norm(left).startswith(norm(away)):
        return rg, lg
    return None


def outcome0_wins(market: dict, home: str, away: str, h: int, a: int, listed: set[tuple[int, int]]) -> bool | None:
    family = market["family"]
    if family not in FULL_TIME:
        return None
    outcomes = [str(x) for x in (market.get("outcomes") or [])]
    if len(outcomes) != 2:
        return None
    yes = _yes(market, home, away, h, a, listed)
    if yes is None:
        return None
    label0 = outcomes[0].lower()
    if family == "spreads":
        return bool(yes) if label0 else None
    if label0 in ("yes", "over"):
        return bool(yes)
    if label0 in ("no", "under"):
        return not bool(yes)
    return None


def _yes(market: dict, home: str, away: str, h: int, a: int, listed: set[tuple[int, int]]):
    family = market["family"]
    line = market.get("_line", "missing")
    if line == "missing":
        line = line_of(market)
    outcomes = [str(x) for x in (market.get("outcomes") or [])]
    if family == "moneyline":
        label = market.get("group") or ""
        if "draw" in label.lower():
            return h == a
        if norm(label) == norm(home):
            return h > a
        if norm(label) == norm(away):
            return a > h
        return None
    if family == "totals" and line is not None:
        return (h + a) > line
    if family == "soccer_team_totals" and line is not None:
        group = market.get("group") or ""
        if norm(group).startswith(norm(home) + " "):
            goals = h
        elif norm(group).startswith(norm(away) + " "):
            goals = a
        else:
            return None
        return goals > line
    if family == "both_teams_to_score":
        return h >= 1 and a >= 1
    if family == "spreads" and line is not None:
        group = market.get("group") or ""
        favorite_home = norm(group).startswith(norm(home))
        margin = (h - a) if favorite_home else (a - h)
        covered = margin >= int(abs(line) + 0.5) if line < 0 else margin > line
        favorite = home if favorite_home else away
        other = away if favorite_home else home
        winner = favorite if covered else other
        return norm(outcomes[0]) == norm(winner)
    if family == "soccer_exact_score":
        label = market.get("group") or ""
        if "any other" in label.lower():
            return (h, a) not in listed
        parsed = market.get("_exact")
        if parsed is None and "_exact" not in market:
            parsed = parse_exact(label, home, away)
        if parsed is None:
            return None
        return (h, a) == parsed
    return None


def win_vector(market: dict, home: str, away: str, listed: set[tuple[int, int]]) -> np.ndarray | None:
    """Outcome-0 win indicator on the 0–20 grid. None if the contract is not a regulation-score contract."""
    if market["family"] not in FULL_TIME:
        return None
    market["_line"] = line_of(market)
    if market["family"] == "soccer_exact_score" and "any other" not in (market.get("group") or "").lower():
        market["_exact"] = parse_exact(market.get("group") or "", home, away)
    probe = outcome0_wins(market, home, away, 0, 0, listed)
    if probe is None and outcome0_wins(market, home, away, 1, 0, listed) is None:
        return None
    hs = np.arange(GRID)
    hh, aa = np.meshgrid(hs, hs, indexing="ij")
    out = np.empty(hh.size, dtype=np.float64)
    for i, (h, a) in enumerate(zip(hh.ravel(), aa.ravel())):
        bit = outcome0_wins(market, home, away, int(h), int(a), listed)
        if bit is None:
            return None
        out[i] = 1.0 if bit else 0.0
    return out
