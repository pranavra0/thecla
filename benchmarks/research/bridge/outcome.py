"""Search short bridge events using pairwise next-token likelihoods on local llama.cpp."""

import argparse
import asyncio
import json
import math
import random
from dataclasses import asdict, dataclass
from itertools import product
from pathlib import Path
from time import perf_counter
from typing import Annotated

import httpx2 as httpx
from pydantic import BaseModel, Field, ValidationError

from benchmarks.research.mechanism_screen import cool_gpu

MODEL = "qwen3-8b-instruct"
PLAN_CAP = 168
PROSE_CAP = 88
DIRECT_CAP = (PLAN_CAP + PROSE_CAP) // 2


class Plan(BaseModel):
    foil: str
    events: Annotated[list[str], Field(min_length=3, max_length=3)]


@dataclass(frozen=True)
class Candidates:
    foil: str
    events: list[str]


class Bridge(BaseModel):
    opening: str = Field(min_length=1)
    ending: str = Field(min_length=1)

    def boundaries(self) -> str:
        return f"Opening\n{self.opening}\n\nEnding\n{self.ending}"


class Case(BaseModel):
    id: str
    opening: str
    endings: tuple[str, str]
    bridges: tuple[str, str]

    def target(self, index: int) -> Bridge:
        return Bridge(opening=self.opening, ending=self.endings[index])


@dataclass(frozen=True)
class Call:
    text: str
    input_tokens: int
    output_tokens: int
    seconds: float
    finish: str
    prefill_ms: float
    decode_ms: float


@dataclass(frozen=True)
class Evidence:
    margins: tuple[float, float]
    calls: tuple[Call, Call]

    @property
    def score(self) -> float:
        return sum(self.margins) / 2


def prose_prompt(bridge: Bridge, event: str | None = None) -> str:
    prompt = (
        "Supply the missing one or two sentences between the opening and ending. "
        "Make the ending follow concretely and preserve the voice. "
        "Return only the missing prose.\n\n" + bridge.boundaries()
    )
    if event:
        prompt += "\n\nEvent to convey in the missing sentences\n" + event
    return prompt


def plan_prompt(bridge: Bridge) -> str:
    return (
        "Find three different concrete actions or observations that could go between "
        "these passages and make the ending follow. Express each event in one brief "
        "sentence. The event should supply a missing cause. Also give a plausible "
        "alternative ending in the same setting that changes the main outcome. "
        "The alternate outcome should be incompatible with the original.\n\n" + bridge.boundaries()
    )


async def chat(
    client: httpx.AsyncClient, prompt: str, cap: int, seed: int, *, plan: bool = False
) -> Call:
    body = {
        "model": MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.8,
        "top_p": 0.95,
        "max_tokens": cap,
        "seed": seed,
        "cache_prompt": False,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    if plan:
        body["response_format"] = {
            "type": "json_schema",
            "json_schema": {"name": "bridge_plan", "schema": Plan.model_json_schema()},
        }
    start = perf_counter()
    response = await client.post("/v1/chat/completions", json=body)
    response.raise_for_status()
    data = response.json()
    choice = data["choices"][0]
    usage, timings = data["usage"], data["timings"]
    return Call(
        choice["message"]["content"] or "",
        usage["prompt_tokens"],
        usage["completion_tokens"],
        perf_counter() - start,
        choice["finish_reason"],
        timings["prompt_ms"],
        timings["predicted_ms"],
    )


async def choice_margin(
    client: httpx.AsyncClient, prompt: str, first: str, second: str
) -> tuple[float, Call]:
    # Read pre-sampler probabilities so the margin is independent of the sampled token.
    start = perf_counter()
    response = await client.post(
        "/completion",
        json={
            "model": MODEL,
            "prompt": prompt,
            "n_predict": 1,
            "n_probs": 128,
            "temperature": 0,
            "post_sampling_probs": False,
            "cache_prompt": False,
        },
    )
    response.raise_for_status()
    data = response.json()
    timing = data["timings"]
    if data["truncated"]:
        raise ValueError("Scoring exceeded the server's context window.")
    first_step = data["completion_probabilities"][0]
    logits = {item["token"]: item["logprob"] for item in first_step["top_logprobs"]}
    try:
        margin = logits[first] - logits[second]
    except KeyError as error:
        raise ValueError(f"The scoring endpoint omitted the label {error.args[0]!r}.") from error
    if not math.isfinite(margin):
        raise ValueError("The scoring endpoint returned a nonfinite margin.")
    return margin, Call(
        data["content"],
        data["tokens_evaluated"],
        timing["predicted_n"],
        perf_counter() - start,
        data["stop_type"],
        timing["prompt_ms"],
        timing["predicted_ms"],
    )


def contrast_prompt(opening: str, event: str, first: str, second: str) -> str:
    return (
        "Which outcome follows more directly from the intervening event, given the opening? "
        "A restatement of an outcome supplies no evidence for how it happened. "
        "Reply with the letter A or B.\n\n"
        f"Opening: {opening}\nIntervening event: {event}\n\n"
        f"A. {first}\nB. {second}\nAnswer:"
    )


async def evidence(client: httpx.AsyncClient, bridge: Bridge, event: str, foil: str) -> Evidence:
    forward = contrast_prompt(bridge.opening, event, bridge.ending, foil)
    reverse = contrast_prompt(bridge.opening, event, foil, bridge.ending)
    a, call_a = await choice_margin(client, forward, " A", " B")
    b, call_b = await choice_margin(client, reverse, " B", " A")
    return Evidence((a, b), (call_a, call_b))


def get_plan(text: str | None, ending: str) -> Candidates | None:
    try:
        plan = Plan.model_validate_json(text or "")
    except ValidationError:
        return None
    foil = plan.foil.strip()
    events = list(dict.fromkeys(event.strip() for event in plan.events if event.strip()))
    if not events or not foil or foil.casefold() == ending.strip().casefold():
        return None
    return Candidates(foil, events)


async def select(
    client: httpx.AsyncClient, bridge: Bridge, candidates: list[str], foil: str
) -> tuple[int, list[Evidence]]:
    results = [await evidence(client, bridge, candidate, foil) for candidate in candidates]
    return max(range(len(results)), key=lambda index: results[index].score), results


async def run_trial(
    client: httpx.AsyncClient, bridge: Bridge, seed: int, *, compare: bool
) -> dict[str, object]:
    proposal = await chat(client, plan_prompt(bridge), PLAN_CAP, seed, plan=True)
    plan = get_plan(proposal.text, bridge.ending)
    result: dict[str, object] = {"proposal": asdict(proposal), "plan": None}
    if plan is not None:
        index, event_scores = await select(client, bridge, plan.events, plan.foil)
        winner = await chat(client, prose_prompt(bridge, plan.events[index]), PROSE_CAP, seed)
        result.update(
            plan=asdict(plan),
            chosen=index,
            event_scores=[asdict(item) for item in event_scores],
            contrast=asdict(winner),
        )
        if compare:
            first = (
                winner
                if index == 0
                else await chat(client, prose_prompt(bridge, plan.events[0]), PROSE_CAP, seed)
            )
            result["first"] = asdict(first)
    if compare or plan is None:
        direct = await chat(client, prose_prompt(bridge), DIRECT_CAP, seed)
        result["direct"] = asdict(direct)
        if plan is None:
            result.update(first=asdict(direct), contrast=asdict(direct))
        elif compare:
            alternate = await chat(client, prose_prompt(bridge), DIRECT_CAP, seed + 1000)
            direct_index, direct_scores = await select(
                client, bridge, [direct.text, alternate.text], plan.foil
            )
            result.update(
                alternate=asdict(alternate),
                direct_chosen=direct_index,
                direct_scores=[asdict(item) for item in direct_scores],
            )
    return result


async def prepared(
    client: httpx.AsyncClient, case: Case, end: int, drafts: list[str] | None
) -> dict[str, object]:
    bridge = case.target(end)
    contrast = []
    generic = []
    candidates = case.bridges if drafts is None else drafts
    for event in candidates:
        contrast.append(asdict(await evidence(client, bridge, event, case.endings[1 - end])))
        prompt = (
            f"Opening: {bridge.opening}\nIntervening event: {event}\n"
            f"Outcome: {bridge.ending}\nDoes the event explain how the outcome follows? "
            "Answer Yes or No.\nAnswer:"
        )
        margin, cost = await choice_margin(client, prompt, " Yes", " No")
        generic.append({"margin": margin, "call": asdict(cost)})
    result: dict[str, object] = {"contrast": contrast, "generic": generic}
    if drafts is not None:
        result["candidates"] = candidates
        result["echo"] = asdict(
            await evidence(client, bridge, bridge.ending, case.endings[1 - end])
        )
    return result


async def experiment(args: argparse.Namespace, client: httpx.AsyncClient) -> None:
    fixtures = [Case.model_validate(row) for row in json.loads(args.fixture.read_bytes())]
    archived: dict[tuple[str, int], list[str]] = {}
    if args.drafts:
        rows = list(map(json.loads, args.drafts.read_text().splitlines()))
        for row in sorted(rows, key=lambda row: row["seed"]):
            key = row["id"], row["ending"]
            archived.setdefault(key, []).append(row["text"])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if args.output.exists():
        done = {
            (row["id"], row["ending"], row["seed"])
            for row in map(json.loads, args.output.read_text().splitlines())
        }
    replay = {}
    if args.replay_plans:
        replay = {
            (row["id"], row["ending"], row["seed"]): row["plan"]
            for row in map(json.loads, args.replay_plans.read_text().splitlines())
        }
    trials = list(product(fixtures, range(2), [None] if args.prepared else args.seeds))
    random.Random(1741).shuffle(trials)
    with args.output.open("a") as stream:
        for case, end, seed in trials:
            if (case.id, end, seed) in done:
                continue
            await cool_gpu()
            before = perf_counter()
            if args.replay_plans:
                plan = replay[case.id, end, seed]
                if plan is None:
                    continue
                foil = case.endings[1 - end]
                winner, scores = await select(client, case.target(end), plan["events"], foil)
                data = {
                    "foil": foil,
                    "chosen": winner,
                    "scores": [asdict(item) for item in scores],
                }
            elif seed is None:
                drafts = archived[case.id, end] if args.drafts else None
                data = await prepared(client, case, end, drafts)
            else:
                data = await run_trial(client, case.target(end), seed, compare=True)
            row = {
                "id": case.id,
                "ending": end,
                "seed": seed,
                "model": MODEL,
                "elapsed": perf_counter() - before,
                **data,
            }
            print(json.dumps(row, ensure_ascii=False), file=stream, flush=True)


async def run(args: argparse.Namespace) -> None:
    async with httpx.AsyncClient(base_url=args.server, timeout=120) as client:
        if args.bridge:
            bridge = Bridge.model_validate_json(args.bridge.read_bytes())
            await cool_gpu()
            outcome = await run_trial(client, bridge, args.seeds[0], compare=False)
            print(json.dumps(outcome, ensure_ascii=False, indent=2))
        else:
            await experiment(args, client)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--fixture", type=Path)
    group.add_argument("--bridge", type=Path, help="JSON object with opening and ending")
    parser.add_argument("--prepared", action="store_true")
    parser.add_argument("--drafts", type=Path, help="Archived direct drafts for a prepared replay")
    parser.add_argument("--replay-plans", type=Path, help="Rescore saved plans with fixture foils")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--seeds", type=int, nargs="+", default=[41, 42])
    parser.add_argument("--server", default="http://127.0.0.1:18080")
    args = parser.parse_args()
    if args.fixture and args.output is None:
        parser.error("--fixture requires --output.")
    if args.drafts and not (args.fixture and args.prepared):
        parser.error("--drafts requires --fixture and --prepared.")
    if args.replay_plans and (not args.fixture or args.prepared):
        parser.error("--replay-plans requires --fixture without --prepared.")
    asyncio.run(run(args))


if __name__ == "__main__":
    main()
