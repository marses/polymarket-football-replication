"""Check that half-time plus 90-minute score settles the World Cup families."""

from __future__ import annotations

import json
import re
from pathlib import Path

def _repo_root() -> Path:
    here = Path(__file__).resolve()
    for candidate in [here, *here.parents]:
        if (candidate / "REPLICATION_ROOT").exists():
            return candidate
    raise RuntimeError("REPLICATION_ROOT marker not found")


ROOT = _repo_root()
SRC = ROOT / "data" / "raw" / "population_2026" / "wc_deep" / "score_states.jsonl"
OUT = ROOT / "data" / "raw" / "population_2026" / "wc_deep" / "score_validation.json"

def norm(text: str) -> str:
    return text.lower().replace("-", " ").replace(" and ", " ")


LINE = re.compile(r"(-?\d+\.5)")
EXACT = re.compile(r"^(?P<home>.+) (?P<hg>\d+) - (?P<ag>\d+) (?P<away>.+)$")
SCORE = re.compile(r"^(?P<hg>\d+)\s*-\s*(?P<ag>\d+)$")


def winner(market: dict) -> str | None:
    outcomes = market.get("outcomes") or []
    prices = market.get("prices") or []
    if len(outcomes) != len(prices) or not outcomes:
        return None
    picked = [str(outcomes[i]) for i, price in enumerate(prices) if float(price) >= 0.99]
    if len(picked) != 1:
        return None
    return picked[0]


def narrow(lines: list[tuple[float, bool]]) -> set[int]:
    possible = set(range(0, 16))
    for line, over in lines:
        if over:
            possible = {goals for goals in possible if goals > line}
        else:
            possible = {goals for goals in possible if goals < line}
    return possible


def period_lines(markets: list[dict], family: str) -> list[tuple[float, bool]]:
    found = []
    for market in markets:
        if market["family"] != family:
            continue
        match = LINE.search(market["group"] or market["question"])
        won = winner(market)
        if not match or won not in ("Over", "Under"):
            continue
        found.append((float(match.group(1)), won == "Over"))
    return found


def team_lines(markets: list[dict], family: str, team: str) -> list[tuple[float, bool]]:
    found = []
    for market in markets:
        if market["family"] != family:
            continue
        group = market["group"] or ""
        if not norm(group).startswith(norm(team) + " "):
            continue
        match = LINE.search(group)
        won = winner(market)
        if not match or won not in ("Over", "Under"):
            continue
        found.append((float(match.group(1)), won == "Over"))
    return found


def pairs_from(markets: list[dict], home: str, away: str, total_family: str, team_family: str, result_family: str) -> set[tuple[int, int]]:
    home_goals = narrow(team_lines(markets, team_family, home)) if team_family else set(range(0, 16))
    away_goals = narrow(team_lines(markets, team_family, away)) if team_family else set(range(0, 16))
    total = narrow(period_lines(markets, total_family)) if total_family else set(range(0, 31))
    pairs = {(h, a) for h in home_goals for a in away_goals if (h + a) in total}
    result = [m for m in markets if m["family"] == result_family and winner(m) == "Yes"]
    if len(result) == 1:
        label = result[0]["group"]
        if norm(label) == norm(home):
            pairs = {(h, a) for h, a in pairs if h > a}
        elif norm(label) == norm(away):
            pairs = {(h, a) for h, a in pairs if h < a}
        elif "draw" in label.lower() or label == "Draw":
            pairs = {(h, a) for h, a in pairs if h == a}
    return pairs


def exact_score(markets: list[dict]) -> tuple[str, str, int, int] | None:
    winners = []
    for market in markets:
        if market["family"] != "soccer_exact_score" or winner(market) != "Yes":
            continue
        winners.append(market)
    if len(winners) != 1:
        return None
    text = winners[0]["group"] or winners[0]["question"]
    if "any other" in text.lower():
        return None
    match = EXACT.match(text.strip())
    if not match:
        return None
    return match.group("home"), match.group("away"), int(match.group("hg")), int(match.group("ag"))


def predict(market: dict, home: str, away: str, ht: tuple[int, int], ft: tuple[int, int]) -> str | None:
    family = market["family"]
    h1, a1 = ht
    h2, a2 = ft[0] - ht[0], ft[1] - ht[1]
    text = f"{market['group']} {market['question']}"
    line_match = LINE.search(text)
    line = float(line_match.group(1)) if line_match else None
    if family == "moneyline":
        label = market["group"]
        if "draw" in label.lower():
            return "Yes" if ft[0] == ft[1] else "No"
        if norm(label) == norm(home):
            return "Yes" if ft[0] > ft[1] else "No"
        if norm(label) == norm(away):
            return "Yes" if ft[1] > ft[0] else "No"
    if family == "soccer_halftime_result":
        label = market["group"]
        if norm(label) == norm(home):
            return "Yes" if h1 > a1 else "No"
        if norm(label) == norm(away):
            return "Yes" if a1 > h1 else "No"
        return "Yes" if h1 == a1 else "No"
    if family == "soccer_second_half_result":
        label = market["group"]
        if norm(label) == norm(home):
            return "Yes" if h2 > a2 else "No"
        if norm(label) == norm(away):
            return "Yes" if a2 > h2 else "No"
        return "Yes" if h2 == a2 else "No"
    if family == "totals" and line is not None:
        return "Over" if (ft[0] + ft[1]) > line else "Under"
    if family == "first_half_totals" and line is not None:
        return "Over" if (h1 + a1) > line else "Under"
    if family == "second_half_totals" and line is not None:
        return "Over" if (h2 + a2) > line else "Under"
    if family == "soccer_team_totals" and line is not None:
        group = market["group"] or ""
        if norm(group).startswith(norm(home) + " "):
            goals = ft[0]
        elif norm(group).startswith(norm(away) + " "):
            goals = ft[1]
        else:
            goals = None
        if goals is None:
            return None
        return "Over" if goals > line else "Under"
    if family == "soccer_first_half_team_totals" and line is not None:
        group = market["group"] or ""
        goals = h1 if norm(group).startswith(norm(home) + " ") else a1 if norm(group).startswith(norm(away) + " ") else None
        if goals is None:
            return None
        return "Over" if goals > line else "Under"
    if family == "soccer_second_half_team_totals" and line is not None:
        group = market["group"] or ""
        goals = h2 if norm(group).startswith(norm(home) + " ") else a2 if norm(group).startswith(norm(away) + " ") else None
        if goals is None:
            return None
        return "Over" if goals > line else "Under"
    if family == "both_teams_to_score":
        return "Yes" if ft[0] >= 1 and ft[1] >= 1 else "No"
    if family == "both_teams_to_score_first_half":
        return "Yes" if h1 >= 1 and a1 >= 1 else "No"
    if family == "both_teams_to_score_second_half":
        return "Yes" if h2 >= 1 and a2 >= 1 else "No"
    if family == "spreads" and line is not None:
        # group is "Team (-1.5)". A negative number is the favorite's handicap.
        favorite = home if norm(market["group"] or "").startswith(norm(home)) else away
        margin = (ft[0] - ft[1]) if favorite == home else (ft[1] - ft[0])
        covered = margin > abs(line) if line < 0 else margin > line
        # Listed handicaps are negative. Cover means the favorite's margin beats the absolute line.
        if line < 0:
            covered = margin >= int(abs(line) + 0.5)
        other = away if favorite == home else home
        return favorite if covered else other
    if family == "soccer_exact_score":
        label = market["group"] or ""
        if "any other" in label.lower():
            return None
        match = EXACT.match(label.strip())
        if not match:
            return None
        hit = int(match.group("hg")) == ft[0] and int(match.group("ag")) == ft[1]
        return "Yes" if hit else "No"
    return None


def main() -> None:
    rows = [json.loads(line) for line in SRC.read_text().splitlines() if line.strip()]
    summary = {
        "fixtures": len(rows),
        "unique_state": 0,
        "ambiguous": [],
        "gamma_score_mismatch": [],
        "negative_second_half": [],
        "open_markets": 0,
        "checked": 0,
        "mismatches": [],
        "family_checked": {},
        "family_mismatch": {},
    }
    states = []
    for row in rows:
        markets = row["markets"]
        labels = [m["group"] for m in markets if m["family"] == "moneyline" and "draw" not in (m["group"] or "").lower()]
        title = row["events"]["moneyline"]["title"]
        if len(labels) != 2:
            summary["ambiguous"].append({"fixture": row["fixture"], "reason": "moneyline labels", "labels": labels})
            continue

        def position(name: str) -> int:
            direct = title.find(name)
            if direct >= 0:
                return direct
            token = name.replace("-", " ").split(" ")[0]
            return title.find(token)

        home, away = sorted(labels, key=position)
        summary["open_markets"] += sum(not m["closed"] for m in markets)
        exact = exact_score(markets)
        gamma = (row["events"]["moneyline"].get("score") or "").replace(" ", "")
        gamma_match = SCORE.match(gamma)
        if exact is None:
            if not gamma_match:
                summary["ambiguous"].append({"fixture": row["fixture"], "reason": "no 90-minute score", "gamma": gamma})
                continue
            ft = (int(gamma_match.group("hg")), int(gamma_match.group("ag")))
            ml_home = next(m for m in markets if m["family"] == "moneyline" and m["group"] == home)
            ml_draw = next(m for m in markets if m["family"] == "moneyline" and "draw" in (m["group"] or "").lower())
            gamma_draw = ft[0] == ft[1]
            gamma_home = ft[0] > ft[1]
            if (winner(ml_draw) == "Yes") != gamma_draw or (winner(ml_home) == "Yes") != gamma_home:
                summary["ambiguous"].append({
                    "fixture": row["fixture"],
                    "reason": "gamma score disagrees with 90-minute moneyline; extra time is likely",
                    "gamma": gamma,
                })
                continue
            summary.setdefault("gamma_used_for_unlisted_score", []).append(row["fixture"])
        else:
            left, right, hg, ag = exact
            if norm(left) == norm(home) or norm(home).startswith(norm(left)) or norm(left).startswith(norm(home)):
                ft = (hg, ag)
            elif norm(left) == norm(away) or norm(away).startswith(norm(left)) or norm(left).startswith(norm(away)):
                ft = (ag, hg)
            else:
                summary["ambiguous"].append({"fixture": row["fixture"], "reason": "exact-score names", "left": left, "home": home, "away": away})
                continue
            if gamma_match and (int(gamma_match.group("hg")), int(gamma_match.group("ag"))) != ft:
                summary["gamma_score_mismatch"].append({"fixture": row["fixture"], "exact": list(ft), "gamma": gamma})
        ht_pairs = pairs_from(markets, home, away, "first_half_totals", "soccer_first_half_team_totals", "soccer_halftime_result")
        sh_pairs = pairs_from(markets, home, away, "second_half_totals", "soccer_second_half_team_totals", "soccer_second_half_result")
        consistent = {(h, a) for (h, a) in ht_pairs if (ft[0] - h, ft[1] - a) in sh_pairs and ft[0] >= h and ft[1] >= a}
        if len(consistent) != 1:
            summary["ambiguous"].append({
                "fixture": row["fixture"],
                "ft": ft,
                "ht_options": len(ht_pairs),
                "sh_options": len(sh_pairs),
                "consistent": len(consistent),
            })
            continue
        ht = consistent.pop()
        if ft[0] < ht[0] or ft[1] < ht[1]:
            summary["negative_second_half"].append(row["fixture"])
            continue
        summary["unique_state"] += 1
        states.append({"fixture": row["fixture"], "home": home, "away": away, "ht": ht, "ft": ft, "kickoff": row["events"]["moneyline"].get("start_time"), "resolved": row["events"]["moneyline"].get("closed_time")})
        for market in markets:
            if market["family"] not in {
                "moneyline", "totals", "spreads", "soccer_team_totals", "both_teams_to_score",
                "first_half_totals", "soccer_first_half_team_totals", "soccer_halftime_result",
                "second_half_totals", "soccer_second_half_team_totals", "soccer_second_half_result",
                "both_teams_to_score_first_half", "both_teams_to_score_second_half", "soccer_exact_score",
            }:
                continue
            got = winner(market)
            if got is None:
                continue
            pred = predict(market, home, away, ht, ft)
            if pred is None:
                continue
            summary["family_checked"][market["family"]] = summary["family_checked"].get(market["family"], 0) + 1
            summary["checked"] += 1
            if norm(pred) != norm(got):
                summary["family_mismatch"][market["family"]] = summary["family_mismatch"].get(market["family"], 0) + 1
                if len(summary["mismatches"]) < 25:
                    summary["mismatches"].append({
                        "fixture": row["fixture"],
                        "family": market["family"],
                        "group": market["group"],
                        "predicted": pred,
                        "settled": got,
                        "ht": ht,
                        "ft": ft,
                    })
    OUT.write_text(json.dumps({"summary": summary, "states": states}, indent=2))
    print(json.dumps(summary, indent=2)[:4000])
    print("states", len(states))


if __name__ == "__main__":
    main()
