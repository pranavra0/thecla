"""Continue historical 64-word prefixes with raw local Qwen and record span provenance."""

import argparse
import asyncio
import json
from pathlib import Path
from time import perf_counter

import httpx2 as httpx

from benchmarks.research.mechanism_screen import cool_gpu


async def generate(fixture: Path, output: Path) -> None:
    done = (
        {json.loads(line)["key"] for line in output.read_text().splitlines()}
        if output.exists()
        else set()
    )
    async with httpx.AsyncClient(base_url="http://127.0.0.1:8080", timeout=180) as client:
        for doc in json.loads(fixture.read_text()):
            if doc["group"] != "historical-human":
                continue
            for i, window in enumerate(doc["windows"]):
                words = window["text"].split()
                assert len(words) == 128
                opening, target = " ".join(words[:64]), " ".join(words[64:])
                for seed in (41, 42):
                    key = f"{doc['id']}/{i}/{seed}"
                    if key in done:
                        continue
                    await cool_gpu()
                    start = perf_counter()
                    res = await client.post(
                        "/v1/completions",
                        json={
                            "model": "qwen3-8b-base",
                            "prompt": opening,
                            "seed": seed,
                            "temperature": 0.8,
                            "top_p": 0.95,
                            "max_tokens": 180,
                        },
                    )
                    res.raise_for_status()
                    d = res.json()
                    raw = d["choices"][0]["text"]
                    suffix = " ".join(raw.split()[:64])
                    row = dict(
                        key=key,
                        work=doc["source"],
                        id=doc["id"],
                        location=i,
                        seed=seed,
                        opening=opening,
                        historical_suffix=target,
                        raw_completion=raw,
                        suffix=suffix,
                        model="qwen3-8b-base",
                        opening_provenance="historical human",
                        suffix_provenance="model continuation",
                        usage=d["usage"],
                        seconds=perf_counter() - start,
                        eligible=len(suffix.split()) == 64,
                    )
                    with output.open("a") as stream:
                        print(json.dumps(row), file=stream)
                    await asyncio.sleep(2)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("fixture", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    asyncio.run(generate(a.fixture, a.output))
