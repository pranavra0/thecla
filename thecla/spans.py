from __future__ import annotations

import json
import re
from dataclasses import dataclass
from itertools import pairwise

# Sentence boundaries are intentionally heuristic. Paragraph boundaries and
# legacy code-point offsets remain usable for prose with unusual punctuation.
_PARAGRAPH_BREAK = re.compile(r"\n[^\S\n]*\n(?:[^\S\n]*\n)*")
_SENTENCE_BREAK = re.compile(r"""[.!?。！？]+["”’'»）)\]]*(?=\s|$)|[。！？]+""")


@dataclass(frozen=True, slots=True)
class Span:
    kind: str
    source_id: int
    start: int
    end: int


class SpanRegistry:
    def __init__(self) -> None:
        self._spans: dict[str, Span] = {}

    def add(self, kind: str, source_id: int, text: str) -> str:
        prefix = f"{'g' if kind == 'gen' else 'u'}{source_id}"
        self._spans[f"{prefix}.all"] = Span(kind, source_id, 0, len(text))
        rows = [
            f"{kind.upper()} SOURCE {source_id} ({len(text)} code points, {prefix}.all):"
        ]
        cuts = [0]
        for match in _PARAGRAPH_BREAK.finditer(text):
            cuts.extend(match.span())
        cuts.append(len(text))
        for index, (start, end) in enumerate(zip(cuts[::2], cuts[1::2], strict=True)):
            if index:
                rows.append(f"Separator {json.dumps(text[cuts[index * 2 - 1]:start])}")
            if start == end:
                continue
            paragraph = f"{prefix}.p{index}"
            self._spans[paragraph] = Span(kind, source_id, start, end)
            rows.append(f"Paragraph {paragraph}:")
            sentence_cuts = [start]
            for match in _SENTENCE_BREAK.finditer(text, start, end):
                if match.end() < end:
                    sentence_cuts.append(match.end())
            sentence_cuts.append(end)
            for sentence, (left, right) in enumerate(pairwise(sentence_cuts)):
                passage = text[left:right]
                leading = len(passage) - len(passage.lstrip())
                trailing = len(passage) - len(passage.rstrip())
                span_id = f"{paragraph}s{sentence}"
                if leading + trailing < len(passage):
                    self._spans[span_id] = Span(
                        kind, source_id, left + leading, right - trailing
                    )
                    rows.append(f"{span_id} {json.dumps(passage, ensure_ascii=False)}")
                else:
                    rows.append(f"Whitespace {json.dumps(passage, ensure_ascii=False)}")
        return "\n".join(rows)

    def resolve(self, first_id: str, last_id: str | None = None) -> Span:
        first = self._spans.get(first_id)
        if first is None:
            raise ValueError(f"Unknown span {first_id!r}; use a span ID shown in COPY SOURCES.")
        if last_id is None:
            return first
        last = self._spans.get(last_id)
        if last is None:
            raise ValueError(f"Unknown span {last_id!r}; use a span ID shown in COPY SOURCES.")
        if (first.kind, first.source_id) != (last.kind, last.source_id):
            raise ValueError("A span range must use IDs from the same source.")
        if first.start > last.start or first.end > last.end:
            raise ValueError("A span range must be ordered from first passage to last passage.")
        return Span(first.kind, first.source_id, first.start, last.end)
