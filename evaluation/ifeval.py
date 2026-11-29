"""Prepare a deterministic IFEval subset and export responses for its official scorer."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

from evaluation.detectors import load_jsonl


def prepare(
    rows: list[dict[str, Any]], *, limit: int, seed: int
) -> list[dict[str, Any]]:
    if limit < 1:
        raise ValueError("Subset size must be positive")
    ordered = sorted(rows, key=lambda row: row["key"])
    sample = random.Random(seed).sample(ordered, min(limit, len(ordered)))
    return [
        {
            "id": f"ifeval-{row['key']}",
            "genre": "instruction-following",
            "length": "unspecified",
            "brief": row["prompt"],
            "context": "",
            "copy_target": 0.6,
            "checks": {},
            "ifeval_source": row,
        }
        for row in sorted(sample, key=lambda row: row["key"])
    ]


def export(
    tasks: list[dict[str, Any]], results: list[dict[str, Any]], strategy: str
) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    candidates: dict[str, list[dict[str, Any]]] = {}
    for row in results:
        if row["strategy"] == strategy and row["status"] == "complete":
            versions = candidates.setdefault(row["task_id"], [])
            if not any(item["run_key"] == row["run_key"] for item in versions):
                versions.append(row)
    inputs, responses = [], []
    for task in tasks:
        rows = candidates.get(task["id"], [])
        if len(rows) != 1:
            raise ValueError(f"{task['id']} needs exactly one completed run for {strategy}")
        source = task["ifeval_source"]
        if source["prompt"] != task["brief"]:
            raise ValueError(f"{task['id']} prompt differs from the official IFEval input")
        inputs.append(source)
        responses.append({"prompt": source["prompt"], "response": rows[0]["text"]})
    return inputs, responses


def _write(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    subset = commands.add_parser("prepare")
    subset.add_argument("upstream", type=Path)
    subset.add_argument("tasks", type=Path)
    subset.add_argument("--limit", type=int, default=10)
    subset.add_argument("--seed", type=int, default=41271)
    scorer = commands.add_parser("export")
    scorer.add_argument("tasks", type=Path)
    scorer.add_argument("results", type=Path)
    scorer.add_argument("strategy")
    scorer.add_argument("destination", type=Path)
    args = parser.parse_args()
    if args.command == "prepare":
        tasks = prepare(load_jsonl(args.upstream), limit=args.limit, seed=args.seed)
        _write(args.tasks, tasks)
        print(f"Wrote {len(tasks)} tasks")
    else:
        inputs, responses = export(
            load_jsonl(args.tasks), load_jsonl(args.results), args.strategy
        )
        _write(args.destination / "input_data.jsonl", inputs)
        _write(args.destination / "responses.jsonl", responses)
        print(f"Exported {len(inputs)} official evaluator input/response pairs")


if __name__ == "__main__":
    main()
