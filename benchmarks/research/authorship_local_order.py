"""Measure how much ordering can be recovered from adjacent span transitions."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import torch
from authorship_order import BOUNDARY, QWEN
from huggingface_hub import snapshot_download
from transformers import AutoModelForCausalLM, AutoTokenizer


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("excerpts", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    start = time.monotonic()
    path = snapshot_download(
        QWEN[0],
        revision=QWEN[1],
        allow_patterns=["*.json", "*.txt", "model.safetensors"],
        local_files_only=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(path)
    model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.float32).cpu().eval()
    rows = []
    raw = args.excerpts.read_bytes()
    for doc in json.loads(raw):
        for location, window in zip(("opening", "center"), doc["windows"], strict=True):
            spans = BOUNDARY.split(window["text"])
            if len(spans) < 4:
                continue
            middle = (len(spans) - 2) // 2
            originals = list(range(len(spans)))
            swap = originals.copy()
            swap[middle], swap[middle + 1] = swap[middle + 1], swap[middle]
            # Keep each span's token IDs fixed in every position under every ordering.
            # The document-initial span always stays first.
            tokens = [
                tokenizer.encode((" " if i else "") + span, add_special_tokens=False)
                for i, span in enumerate(spans)
            ]
            whole = tokenizer.encode(window["text"], add_special_tokens=False)
            if whole != sum(tokens, []):
                raise ValueError("Tokenization crossed an experimental boundary")
            changes = {
                "original": originals,
                "reverse_interior": [0, *reversed(originals[1:-1]), originals[-1]],
                "swap_center_neighbors": swap,
            }
            edges: dict[tuple[int, int], float] = {}
            for name, order in changes.items():
                edge_total = 0.0
                for left, right in zip(order[:-1], order[1:], strict=True):
                    edge = (left, right)
                    if edge not in edges:
                        ids = torch.tensor([tokens[left] + tokens[right]])
                        labels = ids.clone()
                        labels[:, : len(tokens[left])] = -100
                        loss = model(input_ids=ids, labels=labels, use_cache=False).loss
                        edges[edge] = float(loss) * len(tokens[right])
                    edge_total += edges[edge]
                ids = torch.tensor([sum((tokens[i] for i in order), [])])
                full_loss = float(model(input_ids=ids, labels=ids, use_cache=False).loss)
                rows.append(
                    {
                        "id": doc["id"],
                        "location": location,
                        "group": doc["group"],
                        "treatment": name,
                        "interior_spans": len(spans) - 2,
                        "same_foil": swap == changes["reverse_interior"],
                        "full_nll": full_loss,
                        # The omitted first span is identical for all interventions.
                        # Normalize to the full-document token count for comparable paired deltas.
                        "edge_nll_contribution": edge_total / (ids.shape[1] - 1),
                    }
                )
    result = {
        "protocol": "transition-memory-v1",
        "model": QWEN,
        "input_sha256": hashlib.sha256(raw).hexdigest(),
        "elapsed_cpu_host_seconds": time.monotonic() - start,
        "rows": rows,
    }
    args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
