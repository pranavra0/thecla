"""Test whether the position of obsolete target prose changes a locked revision."""

import argparse
import asyncio
import json
import re
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from typing import TextIO

from benchmarks.research.long_context import LOCK_ASSIGNMENT, TARGET
from thecla.config import load_config
from thecla.document import WritingRequest
from thecla.pipeline import Assembled, Completed, open_pipeline

SEPARATOR = "\n\nExcerpt to replace\n\n"
AUTHORITY_MARKER = re.compile(
    r"^(?:binding\b|signed\b|certified\b|approved\b|[^.!?]{1,45}\binspection\b)",
    re.IGNORECASE,
)
SHAM_MARKER = re.compile(r"^Work record \d+\.", re.IGNORECASE)


def exact_records(source: str, marker: re.Pattern[str]) -> list[str]:
    records = (item.strip() for item in re.split(r"(?:\r?\n){2,}", source))
    return [record for record in records if marker.match(record)]


async def run(
    config_path: Path,
    source: str,
    target: str,
    assignment: str,
    output: TextIO,
    arms: tuple[str, ...],
) -> None:
    config = load_config(config_path)
    config = config.model_copy(
        update={"provider": config.provider.model_copy(update={"cache_prompt": False})}
    )
    request = WritingRequest(prompt=assignment, source=source, target=target, max_output_tokens=224)
    left, right = source.split(target)
    authority = exact_records(source, AUTHORITY_MARKER)
    sham = exact_records(source, SHAM_MARKER)[: len(authority)]
    async with open_pipeline(config) as base:
        for choice in arms:
            body = request
            if choice == "masked-excerpts":
                body = request.model_copy(update={"context_mode": "selective"})

            async def compile_prompt(rendered: WritingRequest, choice: str = choice) -> str:
                prefix, excerpt = rendered.prompt.rsplit(SEPARATOR, maxsplit=1)
                source_material, task = prefix.rsplit("\n\nAssignment\n\n", maxsplit=1)
                if choice.startswith("mask"):
                    source_material = source_material.replace(target, "[Replacement goes here.]")
                    excerpt = "[Replacement goes here.]"
                if choice in {"masked-authority", "masked-sham"}:
                    records = authority if choice == "masked-authority" else sham
                    source_material = (
                        "Source material\n\n" + "\n\n".join(records) + "\n\nEnd of source material"
                    )
                return f"{source_material}{SEPARATOR}{excerpt}\n\nAssignment\n\n{task}"

            pipeline = base if choice == "original" else replace(base, compile=compile_prompt)
            text = ""
            result = None
            async for event in pipeline.run(body):
                if isinstance(event, Assembled):
                    text = event.text
                elif isinstance(event, Completed):
                    result = event
            assert result is not None
            assert text.startswith(left) and text.endswith(right)
            replacement = text[len(left) : len(text) - len(right)]
            row = {
                "arm": choice,
                "source_sha256": sha256(source.encode()).hexdigest(),
                "replacement": replacement,
                "protected_bytes_preserved": True,
                "metrics": result.metrics.model_dump(mode="json"),
                "records": authority
                if choice == "masked-authority"
                else (sham if choice == "masked-sham" else None),
            }
            print(json.dumps(row, ensure_ascii=False), file=output, flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--target", default=TARGET)
    parser.add_argument("--assignment", default=LOCK_ASSIGNMENT)
    parser.add_argument(
        "--arm",
        nargs="+",
        choices=(
            "original",
            "target-first",
            "mask-target",
            "masked-excerpts",
            "masked-authority",
            "masked-sham",
        ),
        default=("original", "target-first", "mask-target"),
    )
    args = parser.parse_args()
    with args.output.open("x") as file:
        asyncio.run(
            run(
                args.config,
                args.source.read_bytes().decode(),
                args.target,
                args.assignment,
                file,
                tuple(args.arm),
            )
        )


if __name__ == "__main__":
    main()
