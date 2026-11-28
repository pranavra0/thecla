"""Run two binary consequence readouts on the frozen narrative bridges."""

import argparse
import json
from pathlib import Path

from score import HERE, evaluate, records


def probes(drafts: Path):
    questions = json.loads((HERE / "probes.json").read_text())
    for case, name, end, prefix, ending in records(drafts):
        if case not in questions:
            continue
        generic = (
            f"Passage: {prefix}\nProposed continuation: {ending.strip()}\n"
            "Does the passage supply a coherent reason for this continuation?\nAnswer:"
        )
        queries = [(f"generic-{name}", end, generic)]
        if end == 0:
            queries.append(
                (f"fact-{name}", 0, f"Passage: {prefix}\nQuestion: {questions[case]}\nAnswer:")
            )
        for label, index, query in queries:
            for answer in ("Yes", "No"):
                yield case, f"{label}-{answer}", index, query, " " + answer


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("drafts", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("command", nargs="+")
    args = parser.parse_args()
    evaluate(list(probes(args.drafts)), args.output, args.command)
