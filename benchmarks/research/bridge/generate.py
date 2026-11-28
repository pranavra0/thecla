"""Generate the two direct candidates per user-supplied ending on a local router."""

import argparse
import asyncio
import json
from pathlib import Path
from time import perf_counter

import httpx2 as httpx

from benchmarks.research.mechanism_screen import cool_gpu

HERE = Path(__file__).parent
MODEL = "qwen3-8b-instruct"


async def generate(output: Path) -> None:
    complete = (
        {
            (row["id"], row["ending"], row["seed"])
            for row in (json.loads(line) for line in output.read_text().splitlines())
        }
        if output.exists()
        else set()
    )
    async with httpx.AsyncClient(base_url="http://127.0.0.1:8080", timeout=120) as client:
        for case in json.loads((HERE / "cases.json").read_text()):
            for end, ending in enumerate(case["endings"]):
                prompt = (
                    "Supply the missing one or two sentences between the opening and ending. "
                    "Make the ending follow concretely and preserve the voice. "
                    "Return only the missing prose."
                    f"\n\nOpening\n{case['opening']}\n\nEnding\n{ending}"
                )
                for seed in (41, 42):
                    if (case["id"], end, seed) in complete:
                        continue
                    await cool_gpu()
                    start = perf_counter()
                    response = await client.post(
                        "/v1/chat/completions",
                        json={
                            "model": MODEL,
                            "messages": [{"role": "user", "content": prompt}],
                            "temperature": 0.8,
                            "top_p": 0.95,
                            "seed": seed,
                            "max_tokens": 120,
                            "chat_template_kwargs": {"enable_thinking": False},
                        },
                    )
                    response.raise_for_status()
                    data = response.json()
                    row = dict(
                        id=case["id"],
                        ending=end,
                        seed=seed,
                        model=MODEL,
                        prompt=prompt,
                        text=data["choices"][0]["message"]["content"],
                        finish=data["choices"][0]["finish_reason"],
                        usage=data["usage"],
                        timings=data.get("timings"),
                        seconds=perf_counter() - start,
                        authorship="model",
                    )
                    with output.open("a") as stream:
                        print(json.dumps(row), file=stream)
                    await asyncio.sleep(3)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    asyncio.run(generate(parser.parse_args().output))
