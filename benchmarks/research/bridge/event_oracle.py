"""Test realization with a supplied causal event versus an incidental fact from the same setting."""

import argparse
import asyncio
import json
import random
from pathlib import Path
from time import perf_counter

import httpx2 as httpx
from generate import HERE, MODEL, cool_gpu


async def main(output: Path):
    facts = json.loads((HERE / "event-facts.json").read_text())
    direct = [json.loads(s) for s in (HERE / "drafts.jsonl").read_text().splitlines()]
    trials = [(r, arm) for r in direct if r["seed"] == 41 for arm in (0, 1)]
    random.Random(41).shuffle(trials)
    done = (
        {(r["id"], r["ending"], r["arm"]) for r in map(json.loads, output.read_text().splitlines())}
        if output.exists()
        else set()
    )
    async with httpx.AsyncClient(base_url="http://127.0.0.1:8080", timeout=180) as client:
        for r, arm in trials:
            k, e = r["id"], r["ending"]
            if (k, e, arm) in done:
                continue
            fact = facts[k][arm][e]
            prompt = r["prompt"] + "\n\nA fact available to the writer\n" + fact
            await cool_gpu()
            start = perf_counter()
            res = await client.post(
                "/v1/chat/completions",
                json={
                    "model": MODEL,
                    "messages": [{"role": "user", "content": prompt}],
                    "temperature": 0.8,
                    "top_p": 0.95,
                    "max_tokens": 120,
                    "seed": 41,
                    "chat_template_kwargs": {"enable_thinking": False},
                },
            )
            res.raise_for_status()
            data = res.json()
            row = dict(
                id=k,
                ending=e,
                arm=arm,
                fact=fact,
                seed=41,
                model=MODEL,
                text=data["choices"][0]["message"]["content"],
                usage=data["usage"],
                seconds=perf_counter() - start,
                authorship="model prose with experimenter-supplied fact",
            )
            with output.open("a") as stream:
                print(json.dumps(row), file=stream)
            await asyncio.sleep(2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    asyncio.run(main(parser.parse_args().output))
