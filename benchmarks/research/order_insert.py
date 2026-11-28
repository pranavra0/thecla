"""Score a beam of insertion positions; every competitor at a depth contains the same text."""

import argparse
import hashlib
import itertools
import json
import random
from pathlib import Path

import torch
from authorship_order import BOUNDARY, QWEN
from order_search import cool_gpu, load_model, score


def insert(schedule, end, width, anchored, score_paths):
    states = [(0,)]
    visited = []
    for depth, item in enumerate(schedule, 1):
        # Every child contains exactly the same multiset of spans. No length correction.
        children = [p[:i] + (item,) + p[i:] for p in states for i in range(1, len(p) + 1)]
        if len(children) == 1:
            states = children
            continue
        lock = (end,) if anchored or depth == len(schedule) else ()
        paths = [c + lock for c in children]
        visited.extend(paths)
        values = score_paths(paths)
        states = [
            child
            for _, child in sorted(
                zip(values, children, strict=True), key=lambda pair: pair[0], reverse=True
            )[:width]
        ]
    return states[0] + (end,), visited


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixture", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    raw = args.fixture.read_bytes()
    model, tok = load_model()
    rows = []
    for doc in json.loads(raw):
        for loc, window in enumerate(doc["windows"]):
            cool_gpu()
            spans = BOUNDARY.split(window["text"])[:6]
            if len(spans) < 4:
                continue
            end = len(spans) - 1
            inner = list(range(1, end))
            ids = [
                tok.encode((" " if i else "") + s, add_special_tokens=False)
                for i, s in enumerate(spans)
            ]
            # Audit arms share queries. A deployed search visits only its selected paths.
            paths = [
                (0, *p, *tail)
                for d in range(2, len(inner) + 1)
                for p in itertools.permutations(inner, d)
                for tail in ([(end,)] if d == len(inner) else [(), (end,)])
            ]
            examples = [(sum((ids[i] for i in p), []), len(ids[0])) for p in paths]
            values, elapsed = score(model, examples)
            cache = dict(zip(paths, values, strict=True))
            costs = {p: len(t) for p, (t, _) in zip(paths, examples, strict=True)}
            optimum = max((p for p in paths if len(p) == len(spans)), key=cache.__getitem__)
            methods = []
            for seed in (41, 42, 43, 44):
                arrival = inner.copy()
                random.Random(f"insert-v1/{doc['id']}/{loc}/{seed}").shuffle(arrival)
                for width, anchored in itertools.product((1, 2, 4), (False, True)):
                    order, visits = insert(
                        arrival,
                        end,
                        width,
                        anchored,
                        lambda paths, data=cache: [data[p] for p in paths],
                    )
                    methods.append(
                        dict(
                            seed=seed,
                            width=width,
                            anchored=anchored,
                            chosen=order,
                            n_queries=len(visits),
                            tokens=sum(costs[p] for p in visits),
                            regret=cache[optimum] - cache[order],
                        )
                    )
            rows.append(
                dict(
                    id=doc["id"],
                    location=loc,
                    group=doc["group"],
                    spans=spans,
                    gold=list(range(end + 1)),
                    optimum=optimum,
                    methods=methods,
                    seconds_oracle=elapsed,
                )
            )
    args.output.write_text(
        json.dumps(
            dict(model=QWEN, source_hash=hashlib.sha256(raw).hexdigest(), rows=rows), indent=2
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
