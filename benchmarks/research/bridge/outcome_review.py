"""Prepare a masked bridge reading or score locked readings against the arm key."""

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

RUBRIC = (
    "Sufficient: the middle supplies or implies an event that makes the ending follow "
    "and does not contradict the opening. Usable: sufficient, with no repeated boundary, "
    "instructions, gratuitous factual changes, or other defects that require intervention. "
    "Prefer usable middles based on specificity, restraint, and voice in context. "
    "Leave preference empty when nothing is usable."
)


def mask(fixture: Path, generated: Path, directory: Path) -> None:
    cases = {row["id"]: row for row in json.loads(fixture.read_bytes())}
    rows = list(map(json.loads, generated.read_text().splitlines()))
    rng = random.Random(60561)
    rng.shuffle(rows)
    sheet, key = [], []
    for index, row in enumerate(rows, 1):
        texts = defaultdict(list)
        for arm in ("direct", "alternate", "contrast", "first"):
            if arm in row:
                texts[row[arm]["text"]].append(arm)
        if "direct_chosen" in row:
            text = row[("direct", "alternate")[row["direct_chosen"]]]["text"]
            texts[text].append("direct-pair")
        passages = list(texts.items())
        rng.shuffle(passages)
        labels = [chr(ord("A") + i) for i in range(len(passages))]
        case, end = cases[row["id"]], row["ending"]
        sheet.append(
            {
                "group": index,
                "opening": case["opening"],
                "ending": case["endings"][end],
                "middles": dict(zip(labels, (text for text, _ in passages), strict=True)),
            }
        )
        key.append(
            {
                "group": index,
                "id": row["id"],
                "ending": end,
                "seed": row["seed"],
                "arms": dict(zip(labels, (arms for _, arms in passages), strict=True)),
            }
        )
    directory.mkdir(parents=True, exist_ok=True)
    for name, data in (("reading", {"rubric": RUBRIC, "groups": sheet}), ("key", key)):
        (directory / f"{name}.json").write_text(
            json.dumps(data, ensure_ascii=False, indent=2) + "\n"
        )


def score(key: Path, reading: Path) -> dict:
    votes = {row["group"]: row for row in json.loads(reading.read_bytes())}
    totals = defaultdict(lambda: defaultdict(lambda: dict(n=0, sufficient=0, usable=0, kept=0)))
    for group in json.loads(key.read_bytes()):
        vote = votes[group["group"]]
        if group["arms"].keys() != vote["marks"].keys():
            raise ValueError(f"Missing or unknown mark for group {group['group']}.")
        preferred = vote["preferred"]
        for label, arms in group["arms"].items():
            mark = vote["marks"][label]
            if mark not in (0, 1, 2) or (label in preferred and mark != 2):
                raise ValueError(f"Invalid mark or preference for group {group['group']}.")
            for arm in arms:
                result = totals[group["seed"]][arm]
                result["n"] += 1
                result["sufficient"] += mark > 0
                result["usable"] += mark == 2
                result["kept"] += label in preferred
    return totals


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    mask_args = sub.add_parser("mask")
    for name in ("fixture", "generated", "directory"):
        mask_args.add_argument(name, type=Path)
    score_args = sub.add_parser("score")
    score_args.add_argument("key", type=Path)
    score_args.add_argument(
        "reading", type=Path, help="Marks are 0 insufficient, 1 sufficient, 2 usable"
    )
    args = parser.parse_args()
    if args.action == "mask":
        mask(args.fixture, args.generated, args.directory)
    else:
        print(json.dumps(score(args.key, args.reading), indent=2))


if __name__ == "__main__":
    main()
