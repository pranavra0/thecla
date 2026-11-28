"""Audit the frozen GPT-2 output detector on the same 128-word order interventions."""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import torch
from authorship_order import render
from transformers import AutoModelForSequenceClassification, AutoTokenizer

MODEL = "openai-community/roberta-base-openai-detector"
REV = "6cba99c003b711c7fe94f8a3aa2be35a792cb6fa"


@torch.inference_mode()
def classify(rows: list[dict], weights: str) -> None:
    model = AutoModelForSequenceClassification.from_pretrained(weights, revision=REV).cpu().eval()
    tokenizer = AutoTokenizer.from_pretrained(weights, revision=REV)
    index = next(i for i, label in model.config.id2label.items() if label.lower() == "fake")
    for r in rows:
        inputs = tokenizer(r["text"], return_tensors="pt")
        assert inputs.input_ids.shape[1] <= 512
        r["score"] = model(**inputs).logits.softmax(-1)[0, index].item()


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("excerpts", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--weights", default=MODEL)
    a = p.parse_args()
    raw = a.excerpts.read_bytes()
    rows = render(json.loads(raw))
    torch.set_num_threads(2)
    start = perf_counter()
    classify(rows, a.weights)
    for row in rows:
        del row["text"]
    a.output.write_text(
        json.dumps(
            dict(
                model=MODEL,
                revision=REV,
                cutoff=0.5,
                source_hash=hashlib.sha256(raw).hexdigest(),
                seconds=perf_counter() - start,
                rows=rows,
            ),
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
