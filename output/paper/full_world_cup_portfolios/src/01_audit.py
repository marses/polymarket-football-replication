"""Coverage, settlement horizons, and payoff-rule check for the whole archive."""
from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import DATA, FULL_TIME, HALF, OFF_GRID, TABLES, WC, WC_ML, ensure, write_json  # noqa: E402
from payoff import line_of, outcome0_wins, parse_exact, win_vector  # noqa: E402


def stage_of(day: str) -> str:
    if day <= "2026-06-27":
        return "group"
    if day <= "2026-07-03":
        return "round of 32"
    if day <= "2026-07-07":
        return "round of 16"
    if day <= "2026-07-11":
        return "quarter-final"
    if day <= "2026-07-15":
        return "semi-final"
    if day <= "2026-07-18":
        return "third-place"
    return "final"


def load_rows() -> list[dict]:
    rows = []
    for line in (WC / "score_states.jsonl").read_text().splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def fee_table() -> pd.DataFrame:
    records = []
    for path in (WC / "fills").glob("*.done.json"):
        obj = json.loads(path.read_text())
        fee = obj.get("fee") or {}
        records.append({
            "condition_id": obj.get("condition_id"),
            "family": obj.get("family"),
            "event_slug": obj.get("event_slug"),
            "fee_rate": fee.get("fee_rate"),
            "fee_exponent": fee.get("fee_exponent"),
            "taker_only_fee": fee.get("taker_only_fee"),
            "source": "wc_deep",
        })
    return pd.DataFrame(records)


def main() -> None:
    ensure()
    rows = load_rows()
    family_counts = Counter()
    fixture_rows = []
    horizon = Counter()
    odd_questions = []
    agree = disagree = skipped = 0
    disagree_examples = []
    tail_diffs = 0
    markets_checked_tail = 0
    max_line = 0.0
    max_listed = 0
    unmapped = 0
    settled_missing = []
    for row in rows:
        title = row["events"]["moneyline"]["title"]
        home, away = title.split(" vs. ")
        day = row["fixture"].rsplit("-", 3)[-3:]
        day = "-".join(day)
        families = sorted({m["family"] for m in row["markets"]})
        for family in families:
            family_counts[family] += 1
        listed = set()
        winner = None
        any_other = False
        for market in row["markets"]:
            if market["family"] != "soccer_exact_score":
                continue
            if "any other" in (market.get("group") or "").lower():
                if market.get("yes_won") is True:
                    any_other = True
                continue
            parsed = parse_exact(market.get("group") or "", home, away)
            if parsed:
                listed.add(parsed)
                max_listed = max(max_listed, parsed[0], parsed[1])
                if market.get("yes_won") is True:
                    winner = parsed
            line = line_of(market)
            if line is not None:
                max_line = max(max_line, abs(line))
        for market in row["markets"]:
            line = line_of(market)
            if line is not None:
                max_line = max(max_line, abs(line))
            question = (market.get("question") or "") + " " + (market.get("group") or "")
            low = question.lower()
            if market["family"] == "moneyline" and any(word in low for word in ("advance", "extra time", "penalt")):
                odd_questions.append((row["fixture"], market["family"], question[:140]))
            if market["family"] in FULL_TIME:
                horizon["regulation_score"] += 1
            elif market["family"] in HALF:
                horizon["half_or_second_half"] += 1
            elif market["family"] in OFF_GRID:
                horizon[market["family"]] += 1
            else:
                horizon["other:" + market["family"]] += 1
            vector = win_vector(market, home, away, listed) if market["family"] in FULL_TIME else None
            if market["family"] in FULL_TIME and vector is None:
                unmapped += 1
            if vector is not None:
                markets_checked_tail += 1
                # Scores outside 0–20. Equivalent if every line is cleared and exact scores share "any other".
                edge = outcome0_wins(market, home, away, 20, 20, listed)
                beyond = outcome0_wins(market, home, away, 21, 21, listed)
                edge2 = outcome0_wins(market, home, away, 20, 0, listed)
                beyond2 = outcome0_wins(market, home, away, 21, 0, listed)
                if edge != beyond or edge2 != beyond2:
                    tail_diffs += 1
        score_string = (row["events"]["moneyline"].get("score") or "")
        parts = score_string.split("-")
        string_score = (int(parts[0]), int(parts[1])) if len(parts) == 2 and parts[0].isdigit() else None
        check_score = winner if winner is not None else (string_score if any_other else None)
        if check_score is None:
            settled_missing.append(row["fixture"])
        else:
            h, a = check_score
            for market in row["markets"]:
                if market["family"] not in FULL_TIME:
                    skipped += 1
                    continue
                pred = outcome0_wins(market, home, away, h, a, listed)
                prices = market.get("prices") or []
                if pred is None or not prices:
                    skipped += 1
                    continue
                settled = float(prices[0]) > 0.5
                if settled == bool(pred):
                    agree += 1
                else:
                    disagree += 1
                    if len(disagree_examples) < 12:
                        disagree_examples.append({
                            "fixture": row["fixture"],
                            "family": market["family"],
                            "question": (market.get("question") or "")[:100],
                            "score": check_score,
                            "settled_outcome0": settled,
                            "predicted": bool(pred),
                        })
        has = set(families)
        fixture_rows.append({
            "fixture": row["fixture"],
            "day": day,
            "stage": stage_of(day),
            "knockout": stage_of(day) != "group",
            "home": home,
            "away": away,
            "score_string": score_string,
            "settled_exact": None if winner is None else f"{winner[0]}-{winner[1]}",
            "any_other_won": any_other,
            "n_markets": len(row["markets"]),
            "families": ",".join(families),
            "has_moneyline": "moneyline" in has,
            "has_totals": "totals" in has,
            "has_spreads": "spreads" in has,
            "has_btts": "both_teams_to_score" in has,
            "has_team_totals": "soccer_team_totals" in has,
            "has_exact": "soccer_exact_score" in has,
            "has_half": bool(has & HALF),
            "has_extra_time": "soccer_extra_time" in has,
            "has_penalties": "soccer_penalty_shootout" in has,
            "has_advance": "soccer_team_to_advance" in has,
            "full_time_families_present": len(has & FULL_TIME),
        })
    fixtures = pd.DataFrame(fixture_rows).sort_values("fixture")
    fixtures.to_csv(TABLES / "fixture_universe.csv", index=False)
    fees = fee_table()
    fees.to_parquet(DATA / "condition_fees.parquet", index=False)
    off_ids = []
    for row in rows:
        for market in row["markets"]:
            if market["family"] in OFF_GRID:
                off_ids.append(market["condition_id"])
    fill_names = {path.name.split(".")[0] for path in (WC / "fills").glob("*.parquet")}
    # Parquet names are the condition id.
    off_with_file = sum(1 for cid in off_ids if cid in fill_names or any(name.startswith(cid) for name in fill_names))
    # The filename is the full condition id.
    off_with_file = sum(1 for cid in set(off_ids) if (WC / "fills" / f"{cid}.parquet").exists())
    ml_files = list(WC_ML.glob("*.parquet"))
    summary = {
        "fixtures": int(len(fixtures)),
        "group": int((fixtures.stage == "group").sum()),
        "knockout": int(fixtures.knockout.sum()),
        "stage_counts": fixtures.stage.value_counts().to_dict(),
        "day_min": fixtures.day.min(),
        "day_max": fixtures.day.max(),
        "family_fixture_counts": dict(family_counts),
        "horizon_market_counts": dict(horizon),
        "moneyline_questions_mentioning_advance_or_extra": odd_questions,
        "settlement_agree": agree,
        "settlement_disagree": disagree,
        "settlement_skipped": skipped,
        "settlement_examples": disagree_examples,
        "fixtures_without_a_check_score": settled_missing,
        "unmapped_full_time_markets": unmapped,
        "tail_markets_checked": markets_checked_tail,
        "tail_markets_that_change_past_20": tail_diffs,
        "max_abs_line": max_line,
        "max_listed_exact_goal": max_listed,
        "off_grid_conditions": len(set(off_ids)),
        "off_grid_conditions_with_a_fill_file": off_with_file,
        "moneyline_fill_files": len(ml_files),
        "fee_rows": int(len(fees)),
        "fee_rates": fees.fee_rate.value_counts(dropna=False).to_dict() if len(fees) else {},
        "fee_by_family": fees.groupby("family").fee_rate.agg(["min", "max", "nunique"]).reset_index().to_dict(orient="records") if len(fees) else [],
    }
    write_json(DATA / "audit_summary.json", summary)
    print(json.dumps({k: summary[k] for k in (
        "fixtures", "group", "knockout", "stage_counts", "day_min", "day_max",
        "settlement_agree", "settlement_disagree", "unmapped_full_time_markets",
        "tail_markets_that_change_past_20", "max_abs_line", "off_grid_conditions",
        "off_grid_conditions_with_a_fill_file", "fee_rates",
    )}, indent=2, default=str))
    print("odd questions", len(odd_questions))
    print("missing check score", len(settled_missing))


if __name__ == "__main__":
    main()
