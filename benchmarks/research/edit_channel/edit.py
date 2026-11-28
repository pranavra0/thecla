"""Copyedit a UTF-8 file by scoring sparse lexical replacements on a resident local model."""

import argparse
import json
import subprocess
import sys
from collections.abc import Callable
from contextlib import contextmanager
from pathlib import Path
from time import perf_counter
from typing import BinaryIO

from experiment import MARGIN, independent_docs, proposals


def edit(source: str, score: Callable[[str, str], float], legacy_case: bool = False) -> str:
    output = []
    cursor = 0
    for p in proposals(source, legacy_case):
        original = score(p.prefix, " " + p.old + p.right)
        alternative = score(p.prefix, " " + p.alt + p.right)
        if alternative - original > MARGIN:
            output.extend((source[cursor : p.start], p.alt))
            cursor = p.end
    output.append(source[cursor:])
    return "".join(output)


def query(stream: BinaryIO, replies: BinaryIO, prefix: str, suffix: str) -> tuple[float, int, int]:
    a, b = prefix.encode(), suffix.encode()
    stream.write(f"{len(a)} {len(b)}\n".encode() + a + b)
    stream.flush()
    reply = replies.readline()
    if not reply:
        raise RuntimeError("The scorer exited without returning a likelihood.")
    logp, n, k, _ = reply.split()
    return float(logp), int(n), int(k)


@contextmanager
def resident(command: list[str]):
    with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as proc:
        assert proc.stdin is not None and proc.stdout is not None
        try:
            yield proc.stdin, proc.stdout
        finally:
            proc.stdin.close()
        if proc.wait():
            raise RuntimeError("The local scorer failed.")


def edit_resident(text: str, stdin: BinaryIO, stdout: BinaryIO, legacy_case: bool):
    cache = {}

    def cached_score(prefix: str, suffix: str) -> float:
        if (prefix, suffix) not in cache:
            cache[prefix, suffix] = query(stdin, stdout, prefix, suffix)
        return cache[prefix, suffix][0]

    return edit(text, cached_score, legacy_case), cache


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--legacy-case", action="store_true")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--document", type=Path)
    source.add_argument("--fixture", type=Path)
    parser.add_argument("command", nargs="+")
    args = parser.parse_args()
    docs = (
        {"document": (args.document.read_bytes().decode(), [])}
        if args.document
        else independent_docs(args.fixture)
    )
    with resident(args.command) as (stdin, stdout):
        for name, (source_text, edits) in docs.items():
            start = perf_counter()
            result, cache = edit_resident(source_text, stdin, stdout, args.legacy_case)
            elapsed = perf_counter() - start
            if args.document:
                sys.stdout.buffer.write(result.encode())
            else:
                gold = source_text
                for old, new in edits:
                    gold = gold.replace(old, new)
                print(
                    json.dumps(
                        dict(
                            id=name,
                            text=result,
                            exact=result == gold,
                            seconds=elapsed,
                            queries=len(cache),
                            input_tokens=sum(n + k - 1 for _, n, k in cache.values()),
                            authorship="algorithmic edit of synthetic research source",
                        )
                    ),
                    flush=True,
                )


if __name__ == "__main__":
    main()
