"""Replay the revision layout screen on separate public development dossiers."""

import argparse
import asyncio
from pathlib import Path

from pydantic import TypeAdapter
from tokenizers import Tokenizer

from benchmarks.research.long_context import DECOY, EARLY, LATE, MIDDLE, corpus
from benchmarks.research.revision_order import run
from thecla.config import Settings


class Case(Settings):
    id: str
    early: str
    middle: str
    late: str
    decoy: str
    target: str
    assignment: str

    def source(self, tokenizer: Tokenizer, length: int) -> str:
        ending = f"Working draft\r\n\r\n{self.target}"
        source = corpus(tokenizer, length, ending)
        for prior, current in (
            (EARLY, self.early),
            (MIDDLE, self.middle),
            (LATE, self.late),
            (DECOY, self.decoy),
        ):
            assert source.count(prior) == 1
            source = source.replace(prior, current)
        return source


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("config", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--tokenizer", type=Path, required=True)
    p.add_argument(
        "--fixture", type=Path, default=Path(__file__).with_name("revision-transfer-v1.json")
    )
    p.add_argument("--length", type=int, default=8192)
    p.add_argument("--case")
    args = p.parse_args()
    cases = TypeAdapter(list[Case]).validate_json(args.fixture.read_bytes())
    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    args.output.mkdir(parents=True, exist_ok=True)
    for case in cases:
        if args.case and case.id != args.case:
            continue
        source = case.source(tokenizer, args.length)
        (args.output / f"{case.id}-source.txt").write_bytes(source.encode())
        arms = ("original", "masked-excerpts", "masked-authority", "masked-sham")
        with (args.output / f"{case.id}.jsonl").open("x") as output:
            asyncio.run(run(args.config, source, case.target, case.assignment, output, arms))


if __name__ == "__main__":
    main()
