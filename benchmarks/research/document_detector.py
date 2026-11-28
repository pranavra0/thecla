"""Score complete documents with the pinned GPT-2 output detector on CPU."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

import torch  # ty: ignore[import-not-found]
from transformers import (  # ty: ignore[import-not-found]
    AutoModelForSequenceClassification,
    AutoTokenizer,
)

DETECTOR = "openai-community/roberta-base-openai-detector"
REVISION = "6cba99c003b711c7fe94f8a3aa2be35a792cb6fa"
VERSION = f"{REVISION}+document-v1"
MIN_WORDS = 50
THRESHOLD = 0.5


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--weights", default=DETECTOR)
    args = parser.parse_args()
    torch.set_num_threads(2)
    model = (
        AutoModelForSequenceClassification.from_pretrained(
            args.weights, revision=REVISION, local_files_only=True
        )
        .cpu()
        .eval()
    )
    tokenizer = AutoTokenizer.from_pretrained(
        args.weights, revision=REVISION, local_files_only=True
    )
    label = next(i for i, name in model.config.id2label.items() if name.casefold() == "fake")
    bos, eos = tokenizer.bos_token_id, tokenizer.eos_token_id
    if bos is None or eos is None:
        raise ValueError("Expected a RoBERTa tokenizer with BOS and EOS tokens.")
    width = 510
    with args.results.open() as source, args.output.open("x") as output:
        for line in source:
            row = json.loads(line)
            if row.get("error") is not None:
                continue
            text = row["text"]
            windows = []
            score = None
            if len(text.split()) >= MIN_WORDS:
                tokens = tokenizer.encode(text, add_special_tokens=False, verbose=False)
                for start in range(0, len(tokens), width):
                    window = tokens[start : start + width]
                    ids = [bos, *window, eos]
                    logits = model(input_ids=torch.tensor([ids])).logits
                    mean = float(logits.softmax(-1)[0, label])
                    windows.append({"tokens": len(window), "score": mean})
                if tokens:
                    weighted = sum(window["tokens"] * window["score"] for window in windows)
                    score = weighted / len(tokens)
            result = {
                "id": row["id"],
                "detector": DETECTOR,
                "version": VERSION,
                "flagged": None if score is None else score >= THRESHOLD,
                "score": score,
                "words": len(text.split()),
                "text_sha256": sha256(text.encode()).hexdigest(),
                "windows": windows,
            }
            print(json.dumps(result), file=output, flush=True)


if __name__ == "__main__":
    main()
