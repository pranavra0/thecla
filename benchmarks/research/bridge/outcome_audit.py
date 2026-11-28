"""Audit crossed endings and realized middles with two frozen local detectors."""

import argparse
import hashlib
import json
from itertools import product
from pathlib import Path
from time import perf_counter

import torch
from authorship_order import EDITLENS, score
from authorship_transfer import MODEL, REV, classify

MIN_WORDS = 50
CUTOFF = 0.5


def audit_rows(fixture: Path, generated: Path, excerpts: Path) -> list[dict]:
    cases = {row["id"]: row for row in json.loads(fixture.read_bytes())}
    rows = []

    def add(text: str, **fields) -> None:
        text = " ".join(text.split())
        rows.append(
            {
                **fields,
                "words": len(text.split()),
                "text": text,
                "sha256": hashlib.sha256(text.encode()).hexdigest(),
            }
        )

    for case in cases.values():
        for middle, end in product(range(2), repeat=2):
            text = " ".join([case["opening"], case["bridges"][middle], case["endings"][end]])
            add(
                text,
                group="crossed",
                id=case["id"],
                ending=end,
                middle=middle,
                aligned=middle == end,
                authorship="Codex research fixture",
            )
    for row in map(json.loads, generated.read_text().splitlines()):
        case, end = cases[row["id"]], row["ending"]
        for arm in ("direct", "contrast"):
            middle = row[arm]["text"]
            for scope, text in (
                ("full", " ".join([case["opening"], middle, case["endings"][end]])),
                ("middle", middle),
            ):
                add(
                    text,
                    group=scope,
                    arm=arm,
                    id=row["id"],
                    ending=end,
                    seed=row["seed"],
                    authorship=(
                        "Codex boundaries and Qwen3-8B middle" if scope == "full" else "Qwen3-8B"
                    ),
                )
    for control in json.loads(excerpts.read_bytes()):
        if control["authorship"] == "human":
            text = " ".join(control["windows"][0]["text"].split()[:80])
            add(text, group="historical", id=control["id"], authorship="human")
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("fixture", "generated", "excerpts", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--weights", default=MODEL)
    args = parser.parse_args()
    torch.set_num_threads(2)
    start = perf_counter()
    rows = audit_rows(args.fixture, args.generated, args.excerpts)
    eligible = [row for row in rows if row["words"] >= MIN_WORDS]
    score(eligible, EDITLENS, causal=False)
    classify(eligible, args.weights)
    for row in rows:
        del row["text"]
        row["gpt2"] = row.pop("score", None)
        row.setdefault("editlens", None)
    report = {
        "minimum_words": MIN_WORDS,
        "threshold": CUTOFF,
        "editlens": EDITLENS,
        "gpt2_detector": [MODEL, REV],
        "seconds": perf_counter() - start,
        "rows": rows,
    }
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
