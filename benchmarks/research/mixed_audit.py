"""Score source-only, model-only and mixed spans under the two frozen detector protocols."""

import argparse
import hashlib
import json
from difflib import SequenceMatcher
from pathlib import Path
from time import perf_counter

import torch
from authorship_order import EDITLENS, score
from authorship_transfer import MODEL, REV, classify


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("continuations", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--weights", default=MODEL)
    a = p.parse_args()
    torch.set_num_threads(2)
    start = perf_counter()
    raw = a.continuations.read_bytes()
    source = [json.loads(s) for s in raw.splitlines()]
    rows = {}
    for item in source:
        if not item["eligible"]:
            continue
        prefix, gold, new = (item[k] for k in ("opening", "historical_suffix", "suffix"))
        for arm, text, seed in [
            ("historical", prefix + " " + gold, None),
            ("historical-suffix", gold, None),
            ("mixed", prefix + " " + new, item["seed"]),
            ("model-suffix", new, item["seed"]),
        ]:
            key = item["id"], item["location"], seed, arm
            rows[key] = dict(
                id=key[0],
                location=key[1],
                seed=seed,
                arm=arm,
                text=text,
                sha256=hashlib.sha256(text.encode()).hexdigest(),
            )
            if seed is not None:
                rows[key]["longest_reference_match_words"] = (
                    SequenceMatcher(None, new.lower().split(), gold.lower().split(), autojunk=False)
                    .find_longest_match()
                    .size
                )
    scored = list(rows.values())
    score(scored, EDITLENS, causal=False)
    classify(scored, a.weights)
    for row in scored:
        del row["text"]
    a.output.write_text(
        json.dumps(
            dict(
                editlens=EDITLENS,
                gpt2_detector=[MODEL, REV],
                cutoff=0.5,
                input_hash=hashlib.sha256(raw).hexdigest(),
                eligible=sum(s["eligible"] for s in source),
                rows=scored,
                seconds=perf_counter() - start,
            ),
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
