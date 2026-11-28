"""Compare one decode with or without a shared outline against section-wise realization."""

import argparse
import asyncio
import json
from dataclasses import dataclass
from pathlib import Path

from pydantic import Field

from benchmarks.research.long_context import generate
from thecla.config import InstructionStage, Provider, Sampling, Settings
from thecla.document import WritingRequest
from thecla.inference import open_client, openai_generator
from thecla.pipeline import Completed
from thecla.stages import Instruction

TOTAL_TOKENS = 6000
MIN_WORDS = 1800
MAX_WORDS = 2200


class Section(Settings):
    move: str = Field(min_length=1, max_length=280)
    material: str = Field(min_length=1, max_length=220)
    ending: str = Field(min_length=1, max_length=220)


class Outline(Settings):
    sections: tuple[Section, ...]


@dataclass(frozen=True)
class Case:
    id: str
    assignment: str
    separators: tuple[str, ...]


SYSTEM = (
    "Sketch the actual content of a long piece for the assignment. Each section needs a "
    "distinct move, an action or example that makes it possible, and a final consequence. "
    "Choose the actions or the terms of the argument now. A summary of the assignment "
    "does not supply a move. For reported material, use only what the assignment supports. "
    "Separate proposed actions from facts about what has already happened."
)


async def outline(case: Case, endpoint: str) -> tuple[Outline, dict[str, object]]:
    provider = Provider.model_validate(
        {
            "base_url": f"{endpoint.rstrip('/')}/v1",
            "mode": "chat",
            "model": "local-instruct",
            "cache_prompt": False,
        }
    )
    config = InstructionStage(
        provider=provider,
        sampling=Sampling(max_tokens=750, seed=41, temperature=0.65),
        json_mode="schema",
    )
    schema = Outline.model_json_schema()
    schema["properties"]["sections"]["minItems"] = len(case.separators)
    schema["properties"]["sections"]["maxItems"] = len(case.separators)
    prompt = f"Plan exactly {len(case.separators)} sections.\n\n{case.assignment}"
    async with open_client(provider) as client:
        stage = Instruction(config, openai_generator(client, provider), None)
        plan, call = await stage.ask(SYSTEM, prompt, Outline, "outline", schema)
    if len(plan.sections) != len(case.separators):
        raise ValueError("Outline has the wrong number of sections.")
    return plan, call.model_dump(mode="json")


def planned_brief(case: Case, plan: Outline) -> str:
    notes = "\n".join(
        f"{i}. {section.move} Material: {section.material} Consequence: {section.ending}"
        for i, section in enumerate(plan.sections, start=1)
    )
    return f"Assignment\n\n{case.assignment}\n\nContent outline\n\n{notes}"


def in_one_call(case: Case, plan: Outline | None, server: str) -> tuple[str, list[dict]]:
    request = WritingRequest(
        prompt=case.assignment if plan is None else planned_brief(case, plan),
        task="compose",
        max_output_tokens=TOTAL_TOKENS,
    )
    result = generate(server, request)
    if not isinstance(result.terminal, Completed):
        raise ValueError(result.terminal.message)
    return result.output, [result.terminal.metrics.model_dump(mode="json")]


def in_sections(case: Case, plan: Outline, server: str) -> tuple[str, list[dict]]:
    confirmed: list[str] = []
    calls = []
    word_count = 0
    remaining_tokens = TOTAL_TOKENS
    stable = planned_brief(case, plan)
    for i, separator in enumerate(case.separators):
        sections_left = len(case.separators) - i
        words_low = max(180, (MIN_WORDS - word_count) // sections_left)
        words_high = max(words_low + 50, (MAX_WORDS - word_count) // sections_left)
        tokens = remaining_tokens // sections_left
        instruction = (
            f"Write section {i + 1} of {len(case.separators)}, {words_low} to {words_high} words. "
            f"Use the material and consequence for section {i + 1}. "
            "Return its prose without a section heading, numbering or scene separator. "
            "Keep earlier decisions and stated facts. Advance the work without recapping."
        )
        if sections_left == 1:
            instruction += " Resolve the assignment and end the piece now."
        previous = "".join(confirmed)
        prior = f"\n\nProse already written\n\n{previous}" if previous else ""
        prompt = f"{stable}{prior}\n\nCurrent writing instruction\n\n{instruction}"
        result = generate(server, WritingRequest(prompt=prompt, max_output_tokens=tokens))
        if not isinstance(result.terminal, Completed):
            raise ValueError(result.terminal.message)
        metrics = result.terminal.metrics
        if metrics.output_tokens is None:
            raise ValueError("Section scheduling needs decoded token counts.")
        remaining_tokens -= metrics.output_tokens
        text = result.output.strip()
        word_count += len(text.split())
        confirmed.append(separator + text)
        calls.append(metrics.model_dump(mode="json"))
    return "".join(confirmed), calls


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--fixture", type=Path, default=Path(__file__).with_suffix(".json"))
    parser.add_argument("--server", default="http://127.0.0.1:18000")
    parser.add_argument("--provider", default="http://127.0.0.1:18080")
    parser.add_argument("--case", choices=("essay", "report", "fiction"))
    parser.add_argument("--skip-direct", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    for case in (Case(**row) for row in json.loads(args.fixture.read_text())):
        if args.case and case.id != args.case:
            continue
        plan, planner = asyncio.run(outline(case, args.provider))
        (args.output / f"{case.id}-outline.json").write_text(plan.model_dump_json(indent=2))
        arms = (
            ("shared-outline", "sections")
            if args.skip_direct
            else ("direct", "shared-outline", "sections")
        )
        for arm in arms:
            if arm == "sections":
                text, calls = in_sections(case, plan, args.server)
            else:
                text, calls = in_one_call(
                    case, plan if arm == "shared-outline" else None, args.server
                )
            (args.output / f"{case.id}-{arm}.txt").write_bytes(text.encode())
            with (args.output / "results.jsonl").open("a") as file:
                print(
                    json.dumps(
                        {
                            "case": case.id,
                            "arm": arm,
                            "words": len(text.split()),
                            "calls": calls,
                            "planner": None if arm == "direct" else planner,
                        }
                    ),
                    file=file,
                    flush=True,
                )
            print(case.id, arm, len(text.split()), flush=True)


if __name__ == "__main__":
    main()
