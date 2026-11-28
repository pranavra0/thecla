"""Replace the experimenter's event with one inferred locally from the writing brief."""

import argparse
import asyncio
import json
from pathlib import Path
from time import perf_counter

import httpx2 as httpx
from generate import HERE, MODEL, cool_gpu


async def complete(client, prompt: str, cap: int) -> dict:
    start = perf_counter()
    res = await client.post(
        "/v1/chat/completions",
        json={
            "model": MODEL,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.8,
            "top_p": 0.95,
            "seed": 41,
            "max_tokens": cap,
            "chat_template_kwargs": {"enable_thinking": False},
        },
    )
    res.raise_for_status()
    data = res.json()
    return dict(
        text=data["choices"][0]["message"]["content"],
        finish=data["choices"][0]["finish_reason"],
        usage=data["usage"],
        seconds=perf_counter() - start,
    )


async def run(output: Path):
    # The writer sees only the same original direct brief and the model's own inferred event.
    done = (
        {(x["id"], x["ending"]) for x in map(json.loads, output.read_text().splitlines())}
        if output.exists()
        else set()
    )
    direct = [json.loads(s) for s in (HERE / "drafts.jsonl").read_text().splitlines()]
    async with httpx.AsyncClient(base_url="http://127.0.0.1:8080", timeout=180) as client:
        for row in direct:
            if row["seed"] != 41 or (row["id"], row["ending"]) in done:
                continue
            await cool_gpu()
            _, boundaries = row["prompt"].split("\n\nOpening\n", 1)
            prompt = (
                "Infer one concrete event or observation that would cause the given ending "
                "to follow from the opening. State only that event in one short sentence."
                "\n\nOpening\n" + boundaries
            )
            event = await complete(client, prompt, 48)
            prose = await complete(
                client, row["prompt"] + "\n\nA fact available to the writer\n" + event["text"], 120
            )
            result = dict(
                id=row["id"],
                ending=row["ending"],
                seed=41,
                model=MODEL,
                event=event,
                prose=prose,
                authorship="model-inferred event and model prose",
            )
            with output.open("a") as stream:
                print(json.dumps(result), file=stream)
            await asyncio.sleep(2)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    asyncio.run(run(p.parse_args().output))
