"""Test whether resolving an instruction before exposing an obsolete draft helps revision."""

import argparse
import asyncio
import json
import re
from datetime import datetime
from pathlib import Path

from pydantic import Field

from benchmarks.research.long_context import LOCK_ASSIGNMENT, TARGET, run_trial
from thecla.config import InstructionStage, Provider, Sampling, Settings
from thecla.document import WritingRequest, prepare_document
from thecla.inference import open_client, openai_generator
from thecla.stages import Instruction

SYSTEM = (
    "Determine what the current record authorizes for the assignment. Give at most three "
    "short operational facts and cite a source paragraph number for each. Treat agreements, "
    "signed decisions, trial records and drafts according to their stated authority. "
    "An older restriction can be superseded. A later notice without authority cannot "
    "supersede a signed decision. Report an uncertainty only if the record leaves it open."
)
ORACLE = (
    "The west wicket can open after dark only while the approved north-landing horn reaches "
    "the boat. Tarin’s 12 May trial failed, red register entry 225, so a yellow hand lamp "
    "cannot be used. Under the existing permit, the east gate remains the daytime route."
)


class Claim(Settings):
    text: str = Field(min_length=1, max_length=180)
    source: int = Field(ge=1)


class Projection(Settings):
    facts: tuple[Claim, ...] = Field(min_length=1, max_length=3)


def source_paragraphs(request: WritingRequest) -> list[str]:
    document = prepare_document(request)
    assert request.source is not None and document.source_use is not None
    spans = document.source_use.spans
    source = request.source
    paragraphs = [
        block
        for span in spans
        for block in re.split(r"(?:\r?\n){2,}", source[span.start : span.end])
        if block.strip() and block.strip() not in {"Current notice draft", TARGET}
    ]
    return paragraphs


async def plan(endpoint: str, request: WritingRequest) -> tuple[str, dict[str, object]]:
    paragraphs = source_paragraphs(request)
    # Keep contiguous source IDs so rendering can bind each claim to its exact evidence.
    prompt = (
        "\n\n".join(f"[{index}] {block.strip()}" for index, block in enumerate(paragraphs, start=1))
        + "\n\nAssignment\n\n"
        + request.prompt
    )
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
        sampling=Sampling(max_tokens=256, seed=41, temperature=0),
        json_mode="schema",
    )
    async with open_client(provider) as client:
        instruction = Instruction(config, openai_generator(client, provider), None)
        value, metric = await instruction.ask(SYSTEM, prompt, Projection, "project source")
    if any(claim.source > len(paragraphs) for claim in value.facts):
        raise ValueError("The plan cited an unavailable paragraph.")
    bindings = [
        {"claim": claim.text, "id": claim.source, "source": paragraphs[claim.source - 1]}
        for claim in value.facts
    ]
    note = "\n".join(
        f"- {binding['claim']}\n  Evidence: {str(binding['source']).strip()}"
        for binding in bindings
    )
    return note, {"bindings": bindings, "call": metric.model_dump(mode="json")}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--app", default="http://127.0.0.1:18001")
    parser.add_argument("--provider", default="http://127.0.0.1:18080")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    source = args.source.read_bytes().decode()
    request = WritingRequest(
        prompt=LOCK_ASSIGNMENT,
        source=source,
        target=TARGET,
        max_output_tokens=224,
    )
    candidate_start = datetime.now().isoformat()
    note, result = asyncio.run(
        plan(args.provider, request.model_copy(update={"context_mode": "selective"}))
    )
    (args.output / "projection.json").write_text(json.dumps(result, ensure_ascii=False, indent=2))
    learned = request.model_copy(
        update={"prompt": f"{request.prompt}\n\nResolved source facts with evidence\n\n{note}"}
    )
    rows = [run_trial(args.app, args.output, "learned", learned)]
    rows[0]["start"] = candidate_start
    rows[0]["projection"] = result["call"]
    for name, body in (
        ("one-call", request),
        (
            "oracle",
            request.model_copy(
                update={"prompt": f"{request.prompt}\n\nResolved source facts\n\n{ORACLE}"}
            ),
        ),
    ):
        rows.append(run_trial(args.app, args.output, name, body))
    (args.output / "trials.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    )


if __name__ == "__main__":
    main()
