"""Test fixed-set likelihood compensation in matched-budget ordering searches."""

import argparse
import hashlib
import itertools
import json
import random
import time
from collections.abc import Callable
from pathlib import Path

import torch
from authorship_order import BOUNDARY, QWEN
from order_search import cool_gpu, load_model, score


def search(
    inner: list[int],
    end: int,
    width: int,
    mode: str,
    lengths: list[int],
    likelihood: Callable[[tuple[int, ...]], float],
):
    states = [(0,)]
    visited = []
    independent = {i: likelihood((0, i)) for i in inner}
    # The first choice must remain distinguishable after subtracting its baseline.
    # Use a neutral (document-independent) reference instead of the opening here.
    if mode == "neutral":
        independent = {i: likelihood((-1, i)) for i in inner}

    for depth in range(1, len(inner) + 1):
        candidates = [p + (i,) for p in states for i in inner if i not in p]
        if depth == len(inner):
            candidates = [p + (end,) for p in candidates]
        visited.extend(candidates)

        def rank(p, stage=depth):
            value = likelihood(p)
            if stage == len(inner):
                return value
            if mode == "average":
                return value / sum(lengths[i] for i in p[1:])
            if mode == "neutral":
                return value - sum(independent[i] for i in p[1:])
            if mode == "opening" and stage > 1:
                return value - sum(independent[i] for i in p[1:])
            return value

        states = sorted(candidates, key=rank, reverse=True)[:width]
    return states[0], visited


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("excerpts", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    source = args.excerpts.read_bytes()
    start = time.perf_counter()
    model, tokenizer = load_model()
    rows = []
    for doc in json.loads(source):
        for location, window in enumerate(doc["windows"]):
            cool_gpu()
            spans = BOUNDARY.split(window["text"])[:6]
            if len(spans) < 4:
                continue
            ids = [
                tokenizer.encode((" " if i else "") + s, add_special_tokens=False)
                for i, s in enumerate(spans)
            ]
            end = len(spans) - 1
            inner = list(range(1, end))
            random.Random(f"order-search-1/{doc['id']}/{location}").shuffle(inner)
            # Exhaustive diagnostic oracle. The simulated searches see only visited prefixes.
            paths = [
                (0, *p)
                for depth in range(1, len(inner))
                for p in itertools.permutations(inner, depth)
            ]
            complete = [(0, *p, end) for p in itertools.permutations(inner)]
            paths.extend(complete)
            paths.extend([(-1, i) for i in inner])
            neutral = [tokenizer.eos_token_id]
            ids_by_index = dict(enumerate(ids)) | {-1: neutral}
            examples = [
                (sum((ids_by_index[i] for i in p), []), len(ids_by_index[p[0]])) for p in paths
            ]
            values, elapsed = score(model, examples)
            cache = dict(zip(paths, values, strict=True))
            costs = {p: len(t) for p, (t, _) in zip(paths, examples, strict=True)}
            optimum = max(complete, key=cache.__getitem__)
            methods = []
            for width, mode in itertools.product(
                (1, 2, 4), ("raw", "average", "opening", "neutral")
            ):
                chosen, visited = search(
                    inner, end, width, mode, [len(t) for t in ids], cache.__getitem__
                )
                if mode == "neutral":
                    visited += [(-1, i) for i in inner]
                methods.append(
                    dict(
                        width=width,
                        mode=mode,
                        chosen=chosen,
                        n_queries=len(visited),
                        prefill_tokens=sum(costs[p] for p in visited),
                        regret=cache[optimum] - cache[chosen],
                    )
                )
            rows.append(
                dict(
                    id=doc["id"],
                    location=location,
                    group=doc["group"],
                    spans=spans,
                    gold=list(range(end + 1)),
                    optimum=optimum,
                    methods=methods,
                    exhaustive_tokens=sum(costs[p] for p in complete),
                    seconds_oracle=elapsed,
                    queries=[dict(path=p, logp=cache[p]) for p in paths],
                )
            )
    args.output.write_text(
        json.dumps(
            dict(
                model=QWEN,
                source_hash=hashlib.sha256(source).hexdigest(),
                seconds=time.perf_counter() - start,
                rows=rows,
            ),
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
