"""Score a source-grouped RAID sample offline with three pinned detector checkpoints."""

from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import re
from collections import defaultdict
from pathlib import Path

from evaluation.detectors import evaluate

CHECKPOINTS = {
    "gpt2": (
        "openai-community/roberta-base-openai-detector",
        "6cba99c003b711c7fe94f8a3aa2be35a792cb6fa",
        [1, 0],
    ),
    "hc3": (
        "Hello-SimpleAI/chatgpt-detector-roberta",
        "d2b342c61775d5dd0221808a79983ed3b86ffd86",
        [0, 1],
    ),
    "open_pangram": (
        "pangram/editlens_roberta-large",
        "f93e1ace74528cfb48f337ab2fe946fb71a728cb",
        [0, 1 / 3, 2 / 3, 1],
    ),
}
DOMAINS = ("abstracts", "books", "news", "reviews", "wiki")
GENERATORS = ("gpt4", "chatgpt", "llama-chat", "mistral-chat")
THRESHOLD = 0.5


def _digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def select_rows(path: Path) -> list[dict]:
    grouped: dict[str, dict[str, dict[str, dict]]] = defaultdict(lambda: defaultdict(dict))
    with path.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            text = row["generation"]
            if (
                row["domain"] in DOMAINS and row["attack"] == "none"
                and row["model"] in (*GENERATORS, "human") and len(text.split()) >= 100
                and (row["model"] == "human" or row["decoding"] == "greedy")
            ):
                family = grouped[row["domain"]][row["source_id"]]
                prior = family.get(row["model"])
                if prior is None or row["id"] < prior["id"]:
                    family[row["model"]] = row

    records = []
    for domain in DOMAINS:
        families = grouped[domain]
        remaining = sorted(families, key=lambda key: _digest("thecla-raid-20261129:" + key))
        for index in range(16):
            generator = GENERATORS[index % len(GENERATORS)]
            chosen = next(
                key for key in remaining
                if "human" in families[key] and generator in families[key]
            )
            remaining.remove(chosen)
            for model in ("human", generator):
                row = families[chosen][model]
                text = row["generation"]
                original = {
                    "id": row["id"],
                    "authorship": "human" if model == "human" else "ai_generated",
                    "genre": domain,
                    "generator": model,
                    "split": "development" if index < 4 else "held_out",
                    "transformation": "original",
                    "provenance": {key: row[key] for key in (
                        "id", "source_id", "model", "decoding", "repetition_penalty", "attack",
                    )},
                    "text": text,
                }
                records.append(original)
                if index >= 4:
                    excerpt = list(itertools.islice(re.finditer(r"\S+", text), 80))[-1]
                    records.append({
                        **original, "id": row["id"] + ":excerpt",
                        "text": text[:excerpt.end()], "transformation": "first_80_words",
                    })
    return records


def score(rows: list[dict], *, threads: int) -> None:
    import torch  # ty: ignore[import-not-found]
    from transformers import (  # ty: ignore[import-not-found]
        AutoModelForSequenceClassification,
        AutoTokenizer,
    )

    torch.set_num_threads(threads)
    for name, (repo, revision, weights) in CHECKPOINTS.items():
        tokenizer = AutoTokenizer.from_pretrained(repo, revision=revision, local_files_only=True)
        model = AutoModelForSequenceClassification.from_pretrained(
            repo, revision=revision, local_files_only=True
        ).eval()
        weight_tensor = torch.tensor(weights, dtype=torch.float32)
        for batch in itertools.batched(rows, 8):
            texts = [row["text"] for row in batch]
            lengths = [len(ids) for ids in tokenizer(texts, verbose=False)["input_ids"]]
            input_batch = tokenizer(
                texts, padding=True, truncation=True, max_length=512, return_tensors="pt"
            )
            with torch.inference_mode():
                scores = model(**input_batch).logits.softmax(-1) @ weight_tensor
            for row, value, length in zip(batch, scores.tolist(), lengths, strict=True):
                row.setdefault("detector_scores", {})[name] = value
                row.setdefault("detector_tokens_before_truncation", {})[name] = length
        print(f"Scored {len(rows)} texts with {name}", flush=True)
        del model


def disagreement(rows: list[dict]) -> dict[str, dict[str, int]]:
    return {
        f"{left}/{right}": {
            label: sum(
                (row["detector_scores"][left] >= THRESHOLD)
                != (row["detector_scores"][right] >= THRESHOLD)
                for row in rows if row["authorship"] == label
            )
            for label in ("human", "ai_generated")
        }
        for left, right in itertools.combinations(CHECKPOINTS, 2)
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raid_train_none", type=Path)
    parser.add_argument("output", type=Path, help="JSONL scores and source IDs without text")
    parser.add_argument("report", type=Path)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    rows = select_rows(args.raid_train_none)
    score(rows, threads=args.threads)
    subsets = {
        "development": [r for r in rows if r["split"] == "development"],
        "held_out_original": [
            r for r in rows if r["split"] == "held_out" and r["transformation"] == "original"
        ],
        "held_out_excerpt": [r for r in rows if r["transformation"] == "first_80_words"],
    }
    report = {
        "checkpoints": CHECKPOINTS,
        "threshold": THRESHOLD,
        "subsets": {
            name: {"metrics": evaluate(records, THRESHOLD), "disagreement": disagreement(records)}
            for name, records in subsets.items()
        },
    }
    with args.output.open("w", encoding="utf-8") as output:
        for row in rows:
            row["text_sha256"] = _digest(row.pop("text"))
            output.write(json.dumps(row) + "\n")
    args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
