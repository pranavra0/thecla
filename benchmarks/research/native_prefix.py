"""Compare a filled exemplar, the same native frame, and one-call direct chat."""

import argparse
import asyncio
import json
import random
from dataclasses import dataclass
from pathlib import Path

from thecla.config import PipelineConfig, Prompt, Provider, Sampling
from thecla.document import WritingRequest
from thecla.pipeline import Assembled, Completed, Text, open_pipeline

BASE_REVISION = "11c0eaa7581c2cedab123814f676ff44da1bc7b0"
CHAT_REVISION = "7c41481f57cb95916b40956ab2f0b139b296d974"
FRAME = "Publication copybook\n\n${example}Commission\n\n$brief\n\nFinished copy\n\n"
END_COPY = "\n\nEnd of copy"


@dataclass(frozen=True)
class Case:
    id: str
    brief: str
    example_brief: str
    example_output: str
    example_markers: tuple[str, ...]


CASES = (
    Case(
        "kitchen",
        "Write 125–185 words of a first-person story. At closing time in a bakery, a former "
        "apprentice arrives for a bread tin the narrator has been using to prop open a door. "
        "The apron on the tin contains something the apprentice is owed. Keep the narrator "
        "plainspoken. Let a practical action settle who leaves with the tin. End with prose.",
        "A short first-person story about a returned object, in a plainspoken voice.",
        "Gus brought my rake back with a new handle. He stood it next to the screen where "
        "I used to stand the old one. I asked how much for the handle. He said two dollars. "
        "I went to the kitchen for my purse. By the time I got back he had the rake in the "
        "truck again. 'I can drop it here,' he said, 'or I can bring it back after I do your "
        "side.' He'd seen the branches down. I gave him the two dollars through the window.",
        ("gus", "rake", "branches", "purse", "two dollars"),
    ),
    Case(
        "ferry-notice",
        "In 105–145 words, write a plain notice for passengers who come to Brunton ferry with "
        "a bicycle. All trips leave from the lower landing until Friday evening while steps "
        "at the upper landing are repaired. The Tuesday 6:15 departure is cancelled. Bring "
        "any reservation to the lower landing. Existing tickets are still valid. The lower "
        "landing has no bike racks. Give riders a useful sequence without adding services.",
        "A short public notice giving the changes first, then a sequence for the reader.",
        "Pick up library holds at the Havelock annex from Monday. The main counter stays "
        "closed while the floor is replaced. Keep the message that tells you your book is "
        "ready and show it at the annex desk. The return slot on Pearl Street is still "
        "open, even while the counter is closed. If you have a heavy box to return, carry "
        "it to the annex desk instead. The slot fits individual books.",
        ("havelock", "pearl street", "books", "annex", "floor"),
    ),
    Case(
        "invoice",
        "Write 125–185 words for a small pottery co-op's board. Compare two proposals for "
        "handling a faulty kiln: refund one workshop or move it to the annex. Refunds total "
        "$420. The annex quote is $310 and excludes transport. No transport quote exists. "
        "The board has a $420 limit and decides on Thursday. Recommend a conditional decision "
        "and identify the missing fact. Use a measured, concrete voice and keep all numbers.",
        "A short one-paragraph recommendation to a cooperative's board about an estimate.",
        "Hold the vote on the reading room curtain until Nora hears from the fitter. We can "
        "cover the $90 deposit now. The ceiling hooks aren't on the quote, so we don't yet "
        "know whether we can finish the job for the $240 set aside. If the fitter includes "
        "four hooks and leaves the total below $240, ask him for a date. If he can't, bring "
        "the quote back to the next meeting. The old curtain can stay up for another month.",
        ("nora", "curtain", "hooks", "$240", "reading room"),
    ),
)


async def generate(case: Case, arm: str, seed: int, url: str) -> dict[str, object]:
    chat = arm == "chat"
    sample = (
        f"Commission\n\n{case.example_brief}\n\nFinished copy\n\n"
        f"{case.example_output}{END_COPY}\n\n"
    )
    prompt = (
        Prompt(template="$brief")
        if chat
        else Prompt(template=FRAME, example=sample if arm == "example" else "")
    )
    provider = Provider.model_validate(
        {
            "mode": "chat" if chat else "completion",
            "model": "local-instruct" if chat else "local-base",
            "revision": CHAT_REVISION if chat else BASE_REVISION,
            "base_url": f"{url.rstrip('/')}/v1",
            "cache_prompt": False,
        }
    )
    config = PipelineConfig(
        name=arm,
        provider=provider,
        prompt=prompt,
        stages=("compile", "generate", "assemble"),
        sampling=Sampling(
            max_tokens=370,
            seed=seed,
            stop=() if chat else (END_COPY, "\n\nCommission", "\n\nFinished copy"),
        ),
    )
    output: list[str] = []
    done = None
    async with open_pipeline(config) as pipeline:
        async for event in pipeline.run(WritingRequest(prompt=case.brief)):
            if isinstance(event, Text):
                output.append(event.text)
            elif isinstance(event, Assembled):
                output = [event.text]
            elif isinstance(event, Completed):
                done = event
    assert done is not None
    text = "".join(output)
    return {
        "case": case.id,
        "arm": arm,
        "seed": seed,
        "authorship": "ai",
        "text": text,
        "words": len(text.split()),
        "example_markers": [marker for marker in case.example_markers if marker in text.lower()],
        "metrics": done.metrics.model_dump(mode="json"),
    }


async def run(args: argparse.Namespace) -> None:
    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output / "trials.jsonl"
    existing = [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []
    done = {(row["case"], row["seed"], row["arm"]) for row in existing}
    for case in CASES:
        for seed in (41, 42):
            for arm in args.arm:
                if (case.id, seed, arm) in done:
                    continue
                row = await generate(case, arm, seed, args.endpoint)
                with path.open("a") as file:
                    print(json.dumps(row, ensure_ascii=False), file=file, flush=True)
                print(case.id, seed, arm, row["words"], flush=True)


def mask(output: Path) -> None:
    rows = [json.loads(line) for line in (output / "trials.jsonl").read_text().splitlines()]
    rng = random.Random(2141)
    masked = {}
    key = {}
    for case in CASES:
        options: dict[str, str] = {}
        masked[case.id] = {"brief": case.brief, "options": options}
        indices = [i for i, row in enumerate(rows) if row["case"] == case.id]
        rng.shuffle(indices)
        for label, index in zip("ABCDEFG", indices, strict=False):
            row = rows[index]
            options[label] = row["text"]
            key[f"{case.id}:{label}"] = {field: row[field] for field in ("arm", "seed")}
    (output / "reading.json").write_text(json.dumps(masked, ensure_ascii=False, indent=2))
    (output / "reading-key.json").write_text(json.dumps(key, ensure_ascii=False, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--arm", choices=("chat", "native", "example"), nargs="*", default=[])
    parser.add_argument("--endpoint", default="http://127.0.0.1:18080")
    parser.add_argument("--mask", action="store_true")
    args = parser.parse_args()
    if args.arm:
        asyncio.run(run(args))
    if args.mask:
        mask(args.output)


if __name__ == "__main__":
    main()
