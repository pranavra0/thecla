"""Score single-call copyediting alongside the frozen lexical editor on the fresh fixtures."""

import argparse
import asyncio
import json
import re
from difflib import SequenceMatcher
from pathlib import Path
from time import perf_counter

import httpx2 as httpx
from experiment import independent_docs

from benchmarks.research.mechanism_screen import COPYEDIT_TASK, cool_gpu

TOKEN = re.compile(r"\w+(?:'\w+)*|[^\w\s]")


def changed_tokens(before: str, after: str) -> set[tuple]:
    a, b = TOKEN.findall(before), TOKEN.findall(after)
    changes = SequenceMatcher(a=a, b=b, autojunk=False)
    return {
        (i, j, tuple(b[k:end])) for tag, i, j, k, end in changes.get_opcodes() if tag != "equal"
    }


async def run(fixture: Path, output: Path):
    complete = (
        {json.loads(s)["id"] for s in output.read_text().splitlines()} if output.exists() else set()
    )
    async with httpx.AsyncClient(base_url="http://127.0.0.1:8080", timeout=180) as client:
        for name, (source, edits) in independent_docs(fixture).items():
            if name in complete:
                continue
            expected = source
            for old, new in edits:
                expected = expected.replace(old, new)
            await cool_gpu()
            start = perf_counter()
            res = await client.post(
                "/v1/chat/completions",
                json={
                    "model": "qwen3-8b-instruct",
                    "messages": [{"role": "user", "content": COPYEDIT_TASK + "\n\n" + source}],
                    "temperature": 0.8,
                    "top_p": 0.95,
                    "seed": 41,
                    "max_tokens": 2300,
                    "chat_template_kwargs": {"enable_thinking": False},
                },
            )
            res.raise_for_status()
            data = res.json()
            text = data["choices"][0]["message"]["content"]
            goal, actual = changed_tokens(source, expected), changed_tokens(source, text)
            row = dict(
                id=name,
                text=text,
                authorship="model edit of synthetic research source",
                correct=len(goal & actual),
                other=len(actual - goal),
                exact=text == expected,
                usage=data["usage"],
                seconds=perf_counter() - start,
                timings=data["timings"],
            )
            with output.open("a") as stream:
                print(json.dumps(row), file=stream)
            await asyncio.sleep(2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("fixture", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    asyncio.run(run(args.fixture, args.output))
