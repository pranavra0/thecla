"""Measure reviewer coverage and errors against the public calibration key."""

import argparse
import json
from collections import defaultdict
from pathlib import Path


def read_rows(path: Path) -> dict:
    with path.open(encoding="utf-8") as file:
        rows = [json.loads(line) for line in file if line.strip()]
    indexed = {row["id"]: row for row in rows}
    if len(indexed) != len(rows):
        raise ValueError(f"Duplicate review ID in {path}")
    return indexed


def measure(key: dict, votes: dict) -> dict:
    if votes.keys() - key.keys():
        raise ValueError("A review ID is absent from the calibration key.")
    outcomes = defaultdict(list)
    totals = dict(preference_correct=0, true=0, false=0, false_pass=0, false_failure=0)
    for identifier, vote in votes.items():
        expected = key[identifier]
        correct = vote["winner"] == expected["winner"]
        totals["preference_correct"] += correct
        outcomes[expected["case"]].append("tie" if vote["winner"] == "tie" else correct)
        for side in ("left", "right"):
            if vote[side].keys() != expected[side].keys():
                raise ValueError(f"{identifier} is missing calibration judgments.")
            for criterion, passed in expected[side].items():
                verdict = vote[side][criterion]
                if passed:
                    totals["true"] += 1
                    totals["false_failure"] += not verdict
                else:
                    totals["false"] += 1
                    totals["false_pass"] += verdict
    paired = [pair for pair in outcomes.values() if len(pair) == 2]
    return {
        "reviewed": len(votes),
        "expected": len(key),
        **totals,
        "mirrored_cases": len(paired),
        "order_disagreements": sum(first != second for first, second in paired),
        "missing_ids": sorted(key.keys() - votes.keys()),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("votes", type=Path, nargs="+")
    parser.add_argument(
        "--key", type=Path, default=Path(__file__).with_name("judge-calibration-key.jsonl")
    )
    args = parser.parse_args()
    key = read_rows(args.key)
    print(json.dumps({path.stem: measure(key, read_rows(path)) for path in args.votes}, indent=2))
