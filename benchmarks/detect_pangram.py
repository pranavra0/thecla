"""Audit disclosed writing trials with Pangram's open EditLens checkpoint."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

import torch  # ty: ignore[import-not-found]
from huggingface_hub import snapshot_download
from huggingface_hub.errors import GatedRepoError
from transformers import (  # ty: ignore[import-not-found]
    AutoModelForSequenceClassification,
    AutoTokenizer,
)

DETECTOR = "pangram/editlens_roberta-large"
REVISION = "f93e1ace74528cfb48f337ab2fe946fb71a728cb"
VERSION = f"{REVISION}+document-v1"
MIN_WORDS = 50
WINDOW_TOKENS = 512
THRESHOLD = 0.5
RULE = (
    "Lowercase and normalize whitespace, then score disjoint windows of up to 512 tokens "
    "including special tokens. Average normalized expected EditLens buckets, weighting by "
    "content tokens. Flag at a fixed benchmark threshold of 0.5."
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}")

    try:
        snapshot = snapshot_download(
            DETECTOR,
            revision=REVISION,
            allow_patterns=["*.json", "*.txt", "model.safetensors"],
        )
    except GatedRepoError:
        parser.exit(
            1,
            "Open Pangram requires checkpoint access. Accept the terms at "
            f"https://huggingface.co/{DETECTOR} and authenticate with hf auth login.\n",
        )

    torch.set_num_threads(2)
    tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
    detector = AutoModelForSequenceClassification.from_pretrained(
        snapshot, local_files_only=True
    ).eval()
    bucket_count = detector.config.num_labels
    if bucket_count < 2:
        parser.exit(1, "EditLens must expose at least two score buckets.\n")
    buckets = torch.linspace(0, 1, bucket_count)
    start_token, end_token = tokenizer.bos_token_id, tokenizer.eos_token_id
    if start_token is None or end_token is None:
        parser.exit(1, "The EditLens tokenizer must supply BOS and EOS token IDs.\n")
    window_size = WINDOW_TOKENS - 2

    args.output.mkdir(parents=True, exist_ok=False)
    protocol = dict(detector=DETECTOR, version=VERSION, min_words=MIN_WORDS, rule=RULE)
    (args.output / "protocols.jsonl").write_text(json.dumps(protocol) + "\n", encoding="utf-8")
    with (
        args.results.open(encoding="utf-8") as source,
        (args.output / "predictions.jsonl").open("x", encoding="utf-8") as predictions,
        torch.inference_mode(),
    ):
        for line in source:
            row = json.loads(line)
            if row.get("error") is not None:
                continue
            score = flagged = None
            if row["words"] >= MIN_WORDS:
                text = " ".join(row["text"].lower().split())
                tokens = tokenizer.encode(text, add_special_tokens=False, verbose=False)
                weighted = 0.0
                for start in range(0, len(tokens), window_size):
                    window = tokens[start : start + window_size]
                    ids = [start_token, *window, end_token]
                    probabilities = detector(input_ids=torch.tensor([ids])).logits[0].softmax(-1)
                    expected = float(probabilities.dot(buckets))
                    weighted += expected * len(window)
                if tokens:
                    score = weighted / len(tokens)
                    flagged = score >= THRESHOLD
            prediction = dict(
                id=row["id"],
                detector=DETECTOR,
                version=VERSION,
                flagged=flagged,
                score=score,
                text_sha256=sha256(row["text"].encode()).hexdigest(),
            )
            predictions.write(json.dumps(prediction) + "\n")
            predictions.flush()


if __name__ == "__main__":
    main()
