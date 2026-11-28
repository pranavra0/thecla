"""Measure warm direct and event-search requests alongside GPU board power."""

import argparse
import asyncio
import csv
import json
import random
import subprocess
from bisect import bisect_right
from datetime import datetime
from itertools import pairwise, product
from pathlib import Path

import httpx2 as httpx

from benchmarks.research.bridge.outcome import DIRECT_CAP, Case, chat, prose_prompt, run_trial
from benchmarks.research.mechanism_screen import cool_gpu


async def measure(args: argparse.Namespace) -> None:
    cases = [Case.model_validate(row) for row in json.loads(args.fixture.read_bytes())]
    trials = list(product(cases, range(2), ("direct", "contrast")))
    random.Random(2041).shuffle(trials)
    async with httpx.AsyncClient(base_url=args.server, timeout=120) as client:
        with (
            (args.output / "power.csv").open("x") as trace,
            (args.output / "trials.jsonl").open("x") as trials_output,
        ):
            sampler = subprocess.Popen(
                [
                    "nvidia-smi",
                    "--query-gpu=timestamp,power.draw,memory.used,temperature.gpu",
                    "--format=csv,noheader,nounits",
                    "-lms",
                    "200",
                ],
                stdout=trace,
            )
            try:
                await asyncio.sleep(1)
                for case, ending, arm in trials:
                    await cool_gpu()
                    bridge = case.target(ending)
                    start = datetime.now().isoformat()
                    if arm == "direct":
                        call = await chat(client, prose_prompt(bridge), DIRECT_CAP, args.seed)
                        text = call.text
                    else:
                        result = await run_trial(client, bridge, args.seed, compare=False)
                        contrast = result["contrast"]
                        assert isinstance(contrast, dict)
                        text = contrast["text"]
                    stop = datetime.now().isoformat()
                    row = {
                        "id": case.id,
                        "ending": ending,
                        "seed": args.seed,
                        "arm": arm,
                        "start": start,
                        "stop": stop,
                        "text": text,
                    }
                    print(json.dumps(row, ensure_ascii=False), file=trials_output, flush=True)
                await asyncio.sleep(1)
            finally:
                sampler.terminate()
                sampler.wait()


def summarize(directory: Path) -> dict:
    with (directory / "power.csv").open() as trace:
        samples = list(csv.reader(trace, skipinitialspace=True))
    times = [datetime.strptime(row[0], "%Y/%m/%d %H:%M:%S.%f").timestamp() for row in samples]
    watts = [float(row[1]) for row in samples]

    def power_at(when: float) -> float:
        right = bisect_right(times, when)
        if not 0 < right < len(times):
            raise ValueError("Power trace does not bracket the request window.")
        left = right - 1
        fraction = (when - times[left]) / (times[right] - times[left])
        return watts[left] + fraction * (watts[right] - watts[left])

    rows = []
    for text in (directory / "trials.jsonl").read_text().splitlines():
        row = json.loads(text)
        start, stop = (datetime.fromisoformat(row[k]).timestamp() for k in ("start", "stop"))
        points = [(start, power_at(start))]
        points.extend((t, w) for t, w in zip(times, watts, strict=True) if start < t < stop)
        points.append((stop, power_at(stop)))
        joules = sum(
            (right - left) * (before + after) / 2
            for (left, before), (right, after) in pairwise(points)
        )
        rows.append({**row, "seconds": stop - start, "board_joules": joules})
    return {
        "peak_sampled_mib": max(int(row[2]) for row in samples),
        "peak_sampled_celsius": max(int(row[3]) for row in samples),
        "trials": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixture", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--server", default="http://127.0.0.1:18080")
    parser.add_argument("--seed", type=int, default=41)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    asyncio.run(measure(args))
    print(json.dumps(summarize(args.output), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
