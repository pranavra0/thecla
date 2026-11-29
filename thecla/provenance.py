from __future__ import annotations

import asyncio
from statistics import mean, median
from typing import TYPE_CHECKING

import tiktoken
from pydantic import BaseModel

if TYPE_CHECKING:
    from thecla.halo import Segment


class Provenance(BaseModel):
    base_token_fraction: float
    frontier_token_fraction: float
    user_token_fraction: float
    exact_copied_byte_fraction: float
    boundary_straddling_tokens: int
    selected_spans: int
    mean_span_codepoints: float | None
    median_span_codepoints: float | None
    requested_copy_rate: float
    sample_utilization_rate: float | None
    selected_samples: int
    unused_samples: int
    rejected_samples: int


async def measure(
    text: str,
    segments: list[Segment],
    *,
    requested_copy_rate: float = 0,
    available_samples: int = 0,
    rejected_samples: int = 0,
) -> tuple[int, int, Provenance]:
    return await asyncio.to_thread(
        _measure, text, segments, requested_copy_rate, available_samples, rejected_samples
    )


def _measure(
    text: str,
    segments: list[Segment],
    requested_copy_rate: float,
    available_samples: int,
    rejected_samples: int,
) -> tuple[int, int, Provenance]:
    encoding = tiktoken.get_encoding("o200k_base")
    tokens = encoding.encode_ordinary(text)
    groups = {"base": 0.0, "user": 0.0, "frontier": 0.0}
    sources = []
    selected: set[int] = set()
    lengths: list[int] = []
    end = copied_bytes = 0
    for segment in segments:
        width = len(segment.text.encode("utf-8"))
        if segment.kind != "frontier":
            lengths.append(segment.end - segment.start)
            copied_bytes += width
            if segment.kind == "base":
                selected.add(segment.source_id)
        if width:
            end += width
            sources.append((end, segment.kind))

    copied_tokens = straddling = token_start = source_index = 0
    for token in tokens:
        width = len(encoding.decode_single_token_bytes(token))
        token_end = token_start + width
        position = token_start
        copied = False
        straddling += sources[source_index][0] < token_end
        while position < token_end:
            source_end, kind = sources[source_index]
            overlap_end = min(source_end, token_end)
            groups[kind] += (overlap_end - position) / width
            copied |= kind != "frontier"
            position = overlap_end
            if position == source_end:
                source_index += 1
        copied_tokens += copied
        token_start = token_end

    total = len(tokens)
    return copied_tokens, total, Provenance(
        base_token_fraction=groups["base"] / total if total else 0,
        frontier_token_fraction=groups["frontier"] / total if total else 0,
        user_token_fraction=groups["user"] / total if total else 0,
        exact_copied_byte_fraction=copied_bytes / end if end else 0,
        boundary_straddling_tokens=straddling,
        selected_spans=len(lengths),
        mean_span_codepoints=mean(lengths) if lengths else None,
        median_span_codepoints=median(lengths) if lengths else None,
        requested_copy_rate=requested_copy_rate,
        sample_utilization_rate=len(selected) / available_samples if available_samples else None,
        selected_samples=len(selected),
        unused_samples=max(0, available_samples - len(selected)),
        rejected_samples=rejected_samples,
    )
