"""Synthesize sufficient partial event states from a small, executable specification."""

import argparse
import asyncio
import json
from itertools import combinations, product
from pathlib import Path

from pydantic import Field, model_validator

from benchmarks.research.long_context import generate
from thecla.config import InstructionStage, Provider, Sampling, Settings
from thecla.document import WritingRequest
from thecla.inference import open_client, openai_generator
from thecla.pipeline import Completed
from thecla.stages import Instruction


class Fact(Settings):
    name: str = Field(min_length=1, max_length=130)
    known: bool | None


class LiteralValue(Settings):
    fact: int = Field(ge=0, le=5)
    value: bool


class EventSpec(Settings):
    facts: tuple[Fact, ...] = Field(min_length=1, max_length=6)
    impossible: tuple[tuple[LiteralValue, ...], ...] = Field(max_length=6)
    routes: tuple[tuple[LiteralValue, ...], ...] = Field(min_length=1, max_length=4)

    @model_validator(mode="after")
    def valid_references(self) -> "EventSpec":
        if not all(
            clause
            and len({term.fact for term in clause}) == len(clause)
            and all(term.fact < len(self.facts) for term in clause)
            for clause in self.impossible + self.routes
        ):
            raise ValueError("Each clause needs unique existing fact indices.")
        return self


def sufficient_changes(spec: EventSpec) -> list[tuple[tuple[int, bool], ...]]:
    unknown = [index for index, fact in enumerate(spec.facts) if fact.known is None]

    def holds(clause: tuple[LiteralValue, ...], world: tuple[bool, ...]) -> bool:
        return all(world[term.fact] == term.value for term in clause)

    accepting = rejecting = 0
    selected_values = {key: 0 for key in product(unknown, (False, True))}
    domains = [(False, True) if fact.known is None else (fact.known,) for fact in spec.facts]
    for index, world in enumerate(product(*domains)):
        if any(holds(clause, world) for clause in spec.impossible):
            continue
        bit = 1 << index
        if any(holds(clause, world) for clause in spec.routes):
            accepting |= bit
        else:
            rejecting |= bit
        for slot in unknown:
            selected_values[slot, world[slot]] |= bit

    if not accepting or not rejecting:
        # A contradiction or a result that already follows from the opening alone.
        return []
    for size in range(1, len(unknown) + 1):
        sufficient = []
        for indices in combinations(unknown, size):
            for values in product((False, True), repeat=size):
                change = tuple(zip(indices, values, strict=True))
                possible = accepting | rejecting
                for slot in change:
                    possible &= selected_values[slot]
                if possible & accepting and not possible & rejecting:
                    sufficient.append(change)
        if sufficient:
            return sufficient
    return []


def describe_changes(spec: EventSpec, changes: tuple[tuple[int, bool], ...]) -> list[str]:
    return [
        f"- {'True' if state else 'False'}: {spec.facts[index].name}" for index, state in changes
    ]


PROMPT = (
    "Build a small Boolean model of the concrete situation between the starting passage "
    "and the requested ending. Give facts as short positive propositions. Set known true "
    "or false only when the OPENING settles it; otherwise use null. Mark combinations that "
    "the opening or its rules make impossible. A route is a conjunction of facts that "
    "would make the ending follow from the opening. Give distinct feasible routes if "
    "available. The facts may be actions, states or observations. Name a concrete cause "
    "the characters could enact or observe. Avoid facts that restate the requested outcome. "
    "Use zero-based fact indices. Impossible and routes are arrays of conjunctions."
)


async def infer(opening: str, ending: str, endpoint: str, seed: int) -> tuple[EventSpec, dict]:
    provider = Provider.model_validate(
        {
            "mode": "chat",
            "base_url": f"{endpoint.rstrip('/')}/v1",
            "model": "local-instruct",
            "cache_prompt": False,
        }
    )
    config = InstructionStage(
        provider=provider,
        sampling=Sampling(max_tokens=420, seed=seed, temperature=0.65),
        json_mode="schema",
    )
    async with open_client(provider) as client:
        instruction = Instruction(config, openai_generator(client, provider), None)
        spec, call = await instruction.ask(
            PROMPT,
            f"Opening\n{opening}\n\nRequired ending\n{ending}",
            EventSpec,
            "model event",
        )
    return spec, call.model_dump(mode="json")


def bridge(
    server: str, opening: str, ending: str, notes: list[str]
) -> tuple[str, dict[str, object]]:
    prompt = (
        "Supply one or two sentences to go between the opening and the ending. Make the "
        "ending follow from a concrete event. Continue the voice and return only the missing "
        f"prose.\n\nOpening\n{opening}\n\nEnding\n{ending}"
    )
    if notes:
        prompt += "\n\nFacts to make true in the missing passage\n" + "\n".join(notes)
    result = generate(server, WritingRequest(prompt=prompt, max_output_tokens=144))
    if not isinstance(result.terminal, Completed):
        raise ValueError(result.terminal.message)
    return result.output, result.terminal.metrics.model_dump(mode="json")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixture", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--endpoint", default="http://127.0.0.1:18080")
    parser.add_argument("--app", default="http://127.0.0.1:18000")
    parser.add_argument("--seed", type=int, default=41, help="Planner seed.")
    parser.add_argument("--case", action="append")
    parser.add_argument("--oracle", type=Path)
    args = parser.parse_args()
    oracles = json.loads(args.oracle.read_text()) if args.oracle else {}
    with args.output.open("x") as file:
        for case in json.loads(args.fixture.read_text()):
            if args.case and case["id"] not in args.case:
                continue
            for target, ending in enumerate(case["endings"]):
                opening = case["opening"]
                spec = call = None
                error = None
                try:
                    spec, call = asyncio.run(infer(opening, ending, args.endpoint, args.seed))
                except ValueError as exc:
                    error = str(exc)
                changes = sufficient_changes(spec) if spec else []
                notes = describe_changes(spec, changes[0]) if spec and changes else []
                direct, direct_call = bridge(args.app, opening, ending, [])
                result, result_call = (direct, direct_call)
                if notes:
                    result, result_call = bridge(args.app, opening, ending, notes)
                row = {
                    "id": case["id"],
                    "target": target,
                    "seed": args.seed,
                    "spec": spec.model_dump(mode="json") if spec else None,
                    "changes": changes,
                    "error": error,
                    "notes": notes,
                    "planner": call,
                    "direct": direct,
                    "realized": result,
                    "direct_metrics": direct_call,
                    "realized_metrics": result_call,
                }
                if case["id"] in oracles:
                    reference = EventSpec.model_validate(oracles[case["id"]][target])
                    possible = sufficient_changes(reference)
                    if not possible:
                        raise ValueError("Prepared specification offers no sufficient change.")
                    oracle_notes = describe_changes(reference, possible[0])
                    prose, cost = bridge(args.app, opening, ending, oracle_notes)
                    row["oracle"] = {"notes": oracle_notes, "prose": prose, "metrics": cost}
                print(json.dumps(row, ensure_ascii=False), file=file, flush=True)


if __name__ == "__main__":
    main()
