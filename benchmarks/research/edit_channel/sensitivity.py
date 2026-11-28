"""Summarize saved scores at fixed margins without running the model again."""

import argparse
import json
from collections import Counter
from pathlib import Path

from experiment import FIXTURE, independent_docs, proposals, target_outputs

MARGINS = (0.0, 1.0, 2.0, 3.0, 4.0, 6.0)


def summarize(archive: dict, fixture: Path = FIXTURE) -> dict:
    scores = {(r["prefix"], r["suffix"]): r for r in archive["scores"]}
    counts = {}
    for name, (text, edits) in independent_docs(fixture).items():
        targets = target_outputs(text, edits)
        for mode in ("left-only", "with-right"):
            observed = []
            requests = set()
            for p in proposals(text, archive.get("legacy_case", True)):
                right = p.right if mode == "with-right" else ""
                orig = (p.prefix, " " + p.old + right)
                alt = (p.prefix, " " + p.alt + right)
                requests.update((orig, alt))
                gain = scores[alt]["logp"] - scores[orig]["logp"]
                target = text[: p.start] + p.alt + text[p.end :] in targets
                observed.append((target, gain))
            # Standalone cost for a document in one arm. No cross-document amortization.
            usage = Counter()
            for k in sorted(requests):
                r = scores[k]
                usage.update(
                    prefix_tokens=r["prefix_tokens"],
                    scored_tokens=r["scored_tokens"],
                    seconds=r["seconds"],
                )
            counts.setdefault(mode, {})[name] = dict(
                requests=len(requests),
                compute=usage,
                sites=len(observed),
                margins={
                    t: dict(
                        correct=sum(ok and g > t for ok, g in observed),
                        other=sum(not ok and g > t for ok, g in observed),
                    )
                    for t in MARGINS
                },
            )
    return counts


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--fixture", type=Path, default=FIXTURE)
    args = parser.parse_args()
    print(json.dumps(summarize(json.loads(args.archive.read_text()), args.fixture), indent=2))
