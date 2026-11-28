"""Audit sensitivity to sentence order using two frozen, offline CPU models."""

import argparse
import hashlib
import json
import re
import time
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from transformers import AutoModelForCausalLM, AutoModelForSequenceClassification, AutoTokenizer

EDITLENS = ("pangram/editlens_roberta-large", "f93e1ace74528cfb48f337ab2fe946fb71a728cb")
QWEN = ("Qwen/Qwen2.5-0.5B", "060db6499f32faf8b98477b0a26969ef7d8b9987")
BOUNDARY = re.compile(r'(?<=[.!?])\s+|(?<=[.!?][”"])\s+')


def render(windows: list[dict]) -> list[dict]:
    rows = []
    for document in windows:
        for location, window in zip(("opening", "center"), document["windows"], strict=True):
            spans = BOUNDARY.split(window["text"])
            if len(spans) < 4:
                continue
            treatments = {
                "original": spans,
                "reverse_interior": [spans[0], *reversed(spans[1:-1]), spans[-1]],
            }
            for treatment, ordered in treatments.items():
                text = " ".join(ordered)
                rows.append(
                    {
                        "id": document["id"],
                        "location": location,
                        "source_authorship": document["authorship"],
                        "treatment": treatment,
                        "group": document["group"],
                        "case_id": document["case_id"],
                        "interior_spans": len(spans) - 2,
                        "sha256": hashlib.sha256(text.encode()).hexdigest(),
                        "text": text,
                    }
                )
    return rows


@torch.inference_mode()
def score(rows: list[dict], model_id: tuple[str, str], causal: bool) -> None:
    name, revision = model_id
    path = snapshot_download(
        name,
        revision=revision,
        allow_patterns=["*.json", "*.txt", "model.safetensors"],
        local_files_only=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(path)
    model_class = AutoModelForCausalLM if causal else AutoModelForSequenceClassification
    model = model_class.from_pretrained(path, dtype=torch.float32).cpu().eval()
    for row in rows:
        text = row["text"] if causal else row["text"].lower()
        ids = tokenizer(text, return_tensors="pt", add_special_tokens=not causal).input_ids
        if causal:
            row["nll_nats_per_token"] = float(
                model(input_ids=ids, labels=ids, use_cache=False).loss
            )
            row["nll_tokens_scored"] = ids.shape[1] - 1
        else:
            if ids.shape[1] > 512:
                raise ValueError("Passage exceeds the single-window EditLens protocol")
            logits = model(input_ids=ids).logits[0]
            buckets = torch.linspace(0, 1, len(logits))
            row["editlens"] = float(logits.softmax(-1).dot(buckets))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("excerpts", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.manual_seed(41)
    start = time.monotonic()
    raw = args.excerpts.read_bytes()
    rows = render(json.loads(raw))
    score(rows, EDITLENS, causal=False)
    score(rows, QWEN, causal=True)
    for row in rows:
        del row["text"]
    result = {
        "protocol": "matched-interior-order-v1",
        "editlens": EDITLENS,
        "qwen_base": QWEN,
        "torch": str(torch.__version__),
        "input_sha256": hashlib.sha256(raw).hexdigest(),
        "elapsed_cpu_host_seconds": time.monotonic() - start,
        "rows": rows,
    }
    args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
