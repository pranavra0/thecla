"""Local noisy-channel copyediting with a fixed reversible confusion table."""

import argparse
import hashlib
import json
import re
import subprocess
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

HERE = Path(__file__).resolve().parent
FIXTURE = HERE.parent / "copyedit-transfer-v1.json"
# Closed lexical coverage makes missing error classes visible in the proposal oracle.
PAIRS = (
    ("is", "are"),
    ("was", "were"),
    ("has", "have"),
    ("does", "do"),
    ("goes", "go"),
    ("then", "than"),
    ("its", "it's"),
    ("your", "you're"),
    ("their", "there"),
    ("affect", "effect"),
    ("too", "to"),
)
SWAP = {x: y for a, b in PAIRS for x, y in ((a, b), (b, a))}
WORD = re.compile(r"(?<!\S)([A-Za-z]+(?:'[A-Za-z]+)?)(?![\w'])")
MARGIN = 3.0
CONTROL = {
    "photo-labels": (
        "There are two labels on the reverse of the photograph. The earlier label is in "
        "pencil. Its date was copied from the envelope. We have a second copy, but the "
        "marks on its reverse were made later. Please leave both copies where they are."
    ),
    "service-note": (
        "If the doors go quiet, check the light first. Then look at the number above the "
        "switch. It does sometimes change before the bell rings. The signal is quieter "
        "than the bell. A delay of two seconds has no effect on the reading."
    ),
}


@dataclass(frozen=True)
class Proposal:
    start: int
    end: int
    alt: str
    prefix: str
    old: str
    right: str


def proposals(text: str, legacy_case: bool = False) -> list[Proposal]:
    rows = []
    for m in WORD.finditer(text):
        token = m[1]
        capitalized = token.istitle() if legacy_case else token == token.capitalize()
        if token.lower() not in SWAP or (token != token.lower() and not capitalized):
            continue
        prior = text[: m.start()].rstrip()
        # The fixed cue supplies context for a document-initial candidate.
        context = " ".join(prior.split()[-24:]) or "Document"
        alt = SWAP[token.lower()]
        if capitalized:
            alt = alt.title() if legacy_case else alt.capitalize()
        right = re.match(r"(?:[^\s]*\s+\S+){0,5}[^\s]*", text[m.end() :])[0]
        rows.append(Proposal(m.start(), m.end(), alt, context, token, right))
    return rows


def independent_docs(fixture: Path = FIXTURE) -> dict[str, tuple[str, list[tuple[str, str]]]]:
    docs = {}
    for row in json.loads(fixture.read_text()):
        source, edits = row["source"], row["edits"]
        docs[row["id"]] = (source, edits)
        clean = source
        for old, new in edits:
            assert clean.count(old) == 1
            clean = clean.replace(old, new)
        if edits:
            docs[row["id"] + "-clean"] = (clean, [])
    if fixture.resolve() != FIXTURE:
        return docs
    return docs | {name: (text, []) for name, text in CONTROL.items()}


def target_outputs(source: str, edits: list[tuple[str, str]]) -> set[str]:
    return {source.replace(old, new, 1) for old, new in edits}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--legacy-case", action="store_true", help="Replay the v1 casing rule.")
    parser.add_argument("--fixture", type=Path, default=FIXTURE)
    parser.add_argument("output", type=Path)
    parser.add_argument("command", nargs="*")
    args = parser.parse_args()
    docs = independent_docs(args.fixture)
    plans = {name: proposals(source, args.legacy_case) for name, (source, _) in docs.items()}
    # Score each distinct context once, including identical windows on clean controls.
    queries = dict.fromkeys(
        (p.prefix, " " + word + tail)
        for rows in plans.values()
        for p in rows
        for word in (p.old, p.alt)
        for tail in ("", p.right)
    )
    print(f"{len(queries)} distinct teacher-forced records", flush=True)
    if not args.command:
        return
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists():
        parser.error("Choose a new output path.")
    data = bytearray()
    for prefix, suffix in queries:
        a, b = prefix.encode(), suffix.encode()
        data.extend(f"{len(a)} {len(b)}\n".encode() + a + b)
    result = subprocess.run(args.command, input=data, stdout=subprocess.PIPE, check=True)
    scored = {}
    for key, line in zip(queries, result.stdout.splitlines(), strict=True):
        score, prefill, suffix, seconds = line.split()
        scored[key] = (float(score), int(prefill), int(suffix), float(seconds))
    observations = []
    for name, (source, edits) in docs.items():
        targets = target_outputs(source, edits)
        for mode in ("left-only", "with-right"):
            accepted = []
            available = hits = 0
            for p in plans[name]:
                right = p.right if mode == "with-right" else ""
                old = scored[p.prefix, " " + p.old + right][0]
                new = scored[p.prefix, " " + p.alt + right][0]
                is_target = source[: p.start] + p.alt + source[p.end :] in targets
                available += is_target
                if new - old > MARGIN:
                    hits += is_target
                    accepted.append(
                        dict(
                            start=p.start,
                            end=p.end,
                            old=p.old,
                            new=p.alt,
                            gain=new - old,
                            target=is_target,
                        )
                    )
            # Each matched lexical token yields a single disjoint candidate.
            output = source
            for e in reversed(accepted):
                output = output[: e["start"]] + e["new"] + output[e["end"] :]
            observations.append(
                dict(
                    case=name,
                    mode=mode,
                    defects=len(edits),
                    reachable=available,
                    correct=hits,
                    other=len(accepted) - hits,
                    edits=accepted,
                    text=output,
                    proposals=len(plans[name]),
                )
            )
    totals = Counter()
    for _, n, k, sec in scored.values():
        totals.update(prefix_tokens=n, scored_tokens=k, seconds=sec)
    archive = dict(
        model_command=args.command,
        margin_nats=MARGIN,
        legacy_case=args.legacy_case,
        pairs=PAIRS,
        source_hash=hashlib.sha256(args.fixture.read_bytes()).hexdigest(),
        records=len(queries),
        compute=dict(totals),
        observations=observations,
        scores=[
            dict(
                prefix=p, suffix=s, logp=v[0], prefix_tokens=v[1], scored_tokens=v[2], seconds=v[3]
            )
            for (p, s), v in scored.items()
        ],
    )
    args.output.write_text(json.dumps(archive, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
