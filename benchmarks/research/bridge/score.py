"""Score fixed candidates, generated bridges and crossed binding controls."""

import argparse
import json
import subprocess
from itertools import product
from pathlib import Path

HERE = Path(__file__).parent


def records(drafts: Path):
    generated = [json.loads(line) for line in drafts.read_text().splitlines()]
    for case in json.loads((HERE / "cases.json").read_text()):
        candidates = [(f"fixture-{i}", bridge) for i, bridge in enumerate(case["bridges"])]
        candidates.extend(
            (f"direct-{row['ending']}-{row['seed']}", row["text"])
            for row in generated
            if row["id"] == case["id"]
        )
        for (name, bridge), (e, ending) in product(candidates, enumerate(case["endings"])):
            yield case["id"], name, e, case["opening"] + " " + bridge.strip(), " " + ending
    for name, opening0, opening1, bridge0, bridge1, end0, end1 in json.loads(
        (HERE / "bindings.json").read_text()
    ):
        for rule, action, end in product(range(2), repeat=3):
            prefix = (opening0, opening1)[rule] + " " + (bridge0, bridge1)[action]
            yield name, f"rule-{rule}-{action}", end, prefix, " " + (end0, end1)[end]


def evaluate(rows: list, output: Path, command: list[str]) -> None:
    data = bytearray()
    for _, _, _, prefix, suffix in rows:
        a, b = prefix.encode(), suffix.encode()
        data.extend(f"{len(a)} {len(b)}\n".encode() + a + b)
    run = subprocess.run(
        command, input=bytes(data), capture_output=False, stdout=subprocess.PIPE, check=True
    )
    scores = []
    for (case, candidate, end, _, _), line in zip(rows, run.stdout.splitlines(), strict=True):
        logp, prefix_n, suffix_n, seconds = map(float, line.split())
        scores.append(
            dict(
                id=case,
                candidate=candidate,
                end=end,
                logp=logp,
                prefix_tokens=int(prefix_n),
                suffix_tokens=int(suffix_n),
                seconds=seconds,
            )
        )
    output.write_text(json.dumps(scores, indent=2) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("drafts", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("command", nargs="+")
    args = parser.parse_args()
    evaluate(list(records(args.drafts)), args.output, args.command)


if __name__ == "__main__":
    main()
