"""Enumerate short, locked-endpoint reorderings under local and full-context likelihood."""

import argparse
import hashlib
import itertools
import json
import random
import subprocess
import time
from pathlib import Path

import torch
from authorship_order import BOUNDARY, QWEN
from huggingface_hub import snapshot_download
from transformers import AutoModelForCausalLM, AutoTokenizer


def load_model():
    path = snapshot_download(QWEN[0], revision=QWEN[1], local_files_only=True)
    tokenizer = AutoTokenizer.from_pretrained(path)
    model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.float16).to("cuda").eval()
    return model, tokenizer


def cool_gpu() -> None:
    while (
        int(
            subprocess.check_output(
                [
                    "nvidia-smi",
                    "--query-gpu=temperature.gpu",
                    "--format=csv,noheader,nounits",
                ]
            ).strip()
        )
        > 75
    ):
        time.sleep(3)


def score(
    model: torch.nn.Module, examples: list[tuple[list[int], int]]
) -> tuple[list[float], float]:
    """Sum log probability of each designated suffix; ignore padding and fixed prefix."""
    scores = []
    start = time.perf_counter()
    for offset in range(0, len(examples), 4):
        batch = examples[offset : offset + 4]
        length = max(len(tokens) for tokens, _ in batch)
        ids = torch.tensor(
            [tokens + [0] * (length - len(tokens)) for tokens, _ in batch], device="cuda"
        )
        logits = model(input_ids=ids, use_cache=False).logits
        for i, (tokens, first) in enumerate(batch):
            loss = torch.nn.functional.cross_entropy(
                logits[i, first - 1 : len(tokens) - 1].float(),
                ids[i, first : len(tokens)],
                reduction="sum",
            )
            scores.append(-loss.item())
    return scores, time.perf_counter() - start


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("excerpts", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    raw = args.excerpts.read_bytes()
    start = time.perf_counter()
    model, tokenizer = load_model()
    rows = []
    for doc in json.loads(raw):
        for location, window in enumerate(doc["windows"]):
            cool_gpu()
            # Precommit to the first 2–4 movable spans in each archived window.
            spans = BOUNDARY.split(window["text"])[:6]
            if len(spans) < 4:
                continue
            ids = [
                tokenizer.encode((" " if i else "") + span, add_special_tokens=False)
                for i, span in enumerate(spans)
            ]
            assert sum(ids, []) == tokenizer.encode(" ".join(spans), add_special_tokens=False)
            inner = list(range(1, len(spans) - 1))
            random.Random(f"order-search-1/{doc['id']}/{location}").shuffle(inner)
            paths = [(0, *order, len(spans) - 1) for order in itertools.permutations(inner)]
            edges = sorted({edge for p in paths for edge in itertools.pairwise(p)})
            pairs = [(ids[a] + ids[b], len(ids[a])) for a, b in edges]
            values, edge_time = score(model, pairs)
            weights = dict(zip(edges, values, strict=True))
            edge_scores = [sum(weights[a, b] for a, b in itertools.pairwise(p)) for p in paths]
            candidates = [(sum((ids[i] for i in p), []), len(ids[0])) for p in paths]
            full, full_time = score(model, candidates)
            gold = tuple(range(len(spans)))
            local_rank = sorted(range(len(paths)), key=edge_scores.__getitem__, reverse=True)
            full_rank = sorted(range(len(paths)), key=full.__getitem__, reverse=True)
            rows.append(
                dict(
                    id=doc["id"],
                    location=location,
                    group=doc["group"],
                    spans=spans,
                    paths=paths,
                    local=edge_scores,
                    full=full,
                    gold=paths.index(gold),
                    local_rank=local_rank,
                    full_rank=full_rank,
                    tokens_edges=sum(len(x) for x, _ in pairs),
                    tokens_full=sum(len(x) for x, _ in candidates),
                    seconds_edges=edge_time,
                    seconds_full=full_time,
                )
            )
    archive = dict(
        model=QWEN,
        dtype="float16",
        source_hash=hashlib.sha256(raw).hexdigest(),
        seconds=time.perf_counter() - start,
        gpu_max_allocated=torch.cuda.max_memory_allocated(),
        rows=rows,
    )
    args.output.write_text(json.dumps(archive, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
