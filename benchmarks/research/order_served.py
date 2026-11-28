"""Time interleaved full enumeration and insertion using only the requested candidates."""

import argparse
import itertools
import json
import random
import time
from pathlib import Path

import torch
from authorship_order import BOUNDARY
from order_insert import insert
from order_search import load_model, score


def evaluate(spans, model, tokenizer, schedule, method):
    ids = [
        tokenizer.encode((" " if i else "") + s, add_special_tokens=False)
        for i, s in enumerate(spans)
    ]
    end = len(spans) - 1
    count = tokens = 0

    def score_paths(paths):
        nonlocal count, tokens
        examples = [(sum((ids[i] for i in p), []), len(ids[0])) for p in paths]
        count += len(paths)
        tokens += sum(len(t) for t, _ in examples)
        return score(model, examples)[0]

    start = time.perf_counter()
    if method == "insert":
        order, _ = insert(schedule, end, 2, False, score_paths)
    else:
        paths = [(0, *p, end) for p in itertools.permutations(schedule)]
        values = score_paths(paths)
        order = paths[max(range(len(paths)), key=values.__getitem__)]
    return dict(
        method=method,
        order=order,
        seconds=time.perf_counter() - start,
        tokens=tokens,
        queries=count,
    )


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--fixture", type=Path)
    g.add_argument(
        "--passage", type=Path, help="JSON array: opening, shuffled middle spans, ending"
    )
    args = p.parse_args()
    model, tokenizer = load_model()
    if args.passage:
        spans = json.loads(args.passage.read_text())
        if len(spans) < 3 or not all(isinstance(s, str) and s.strip() for s in spans):
            p.error("Supply an opening, at least one middle span and an ending.")
        result = evaluate(spans, model, tokenizer, list(range(1, len(spans) - 1)), "insert")
        print(" ".join(spans[i] for i in result["order"]))
        return
    for n, doc in enumerate(json.loads(args.fixture.read_text())):
        spans = BOUNDARY.split(doc["windows"][0]["text"])[:6]
        if len(spans) < 4:
            continue
        arrival = list(range(1, len(spans) - 1))
        random.Random(f"insert-v1/{doc['id']}/0/41").shuffle(arrival)
        for method in ("insert", "full") if n % 2 else ("full", "insert"):
            result = evaluate(spans, model, tokenizer, arrival, method)
            print(
                json.dumps(dict(id=doc["id"], gold=list(range(len(spans))), **result)), flush=True
            )


if __name__ == "__main__":
    main()
