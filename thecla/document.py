import re
from collections import Counter
from dataclasses import dataclass
from typing import Annotated, Literal, Self

from pydantic import Field, StringConstraints, model_validator

from .config import Settings
from .stages import Criterion

MAX_TEXT_CHARS = 400_000
Task = Literal["compose", "continue", "rewrite", "naturalize", "copyedit", "adapt"]
ContextMode = Literal["full", "selective", "references"]

TASK_PROMPTS_V1: dict[Task, str] = {
    "compose": (
        "Write the requested piece for its intended reader. Build it around the decisions, "
        "actions or evidence that carry the piece. Treat source claims according to their "
        "stated scope, certainty and date."
    ),
    "continue": (
        "Start immediately after the supplied ending. Carry forward its point of view, "
        "voice and unresolved business. Make the new passage follow from what has happened. "
        "Return only the new passage."
    ),
    "rewrite": (
        "Revise for the stated purpose and reader. Keep the source's material facts, "
        "relationships and degree of certainty unless the assignment explicitly corrects them."
    ),
    "naturalize": (
        "Rewrite stiff or generic phrasing in language this author could use for this reader. "
        "Retain the meaning, register, concrete details and any deliberate repetition."
    ),
    "copyedit": (
        "Fix errors in grammar, usage and punctuation. Keep defensible choices, voice, "
        "formatting and meaning. Leave clean prose alone."
    ),
    "adapt": (
        "Apply the requested voice and form. If an example is given, carry over its stance, "
        "rhythm or structure while keeping facts and phrasing tied to this assignment."
    ),
}

Brief = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, max_length=MAX_TEXT_CHARS)
]


class WritingRequest(Settings):
    prompt: Brief
    criteria: tuple[Criterion, ...] = Field(default=(), max_length=24)
    task: Task | None = None
    source: str | None = Field(default=None, max_length=MAX_TEXT_CHARS)
    references: str | None = Field(default=None, max_length=MAX_TEXT_CHARS)
    target: str | None = Field(default=None, min_length=1, max_length=40_000)
    context_mode: ContextMode = "full"
    max_output_tokens: int | None = Field(default=None, ge=1, le=32768)

    @model_validator(mode="after")
    def validate_document(self) -> Self:
        if len({criterion.id for criterion in self.criteria}) != len(self.criteria):
            raise ValueError("Evaluation criteria must have unique IDs.")
        if self.target is not None:
            if not self.source or not self.target.strip():
                raise ValueError("A revision needs a source and a nonblank excerpt.")
            if self.task in {"compose", "continue"}:
                raise ValueError("A locked excerpt is for revision. Choose an editing task.")
        if self.context_mode == "selective":
            if not self.source:
                raise ValueError("Excerpt selection requires a source.")
            if self.target is None and self.task not in {"compose", "continue"}:
                raise ValueError("Use full source for whole-document edits.")
        if self.context_mode == "references" and (
            self.target is None or not self.references or not self.references.strip()
        ):
            raise ValueError("A reference-only revision needs a locked excerpt and reference text.")
        return self


class SourceSpan(Settings):
    start: int = Field(ge=0)
    end: int = Field(gt=0)


class SourceUse(Settings):
    mode: ContextMode
    source_chars: int
    spans: tuple[SourceSpan, ...]
    reference_chars: int = 0


@dataclass(frozen=True)
class Document:
    brief: str
    source_use: SourceUse | None
    target: SourceSpan | None

    def replace(self, source: str, replacement: str) -> str:
        assert self.target is not None
        return source[: self.target.start] + replacement.strip() + source[self.target.end :]


def target_span(source: str, target: str) -> SourceSpan:
    start = source.find(target)
    if start == -1 or source.find(target, start + 1) != -1:
        raise ValueError("The excerpt must occur exactly once in the source. Use a unique passage.")
    return SourceSpan(
        start=start + len(target) - len(target.lstrip()),
        end=start + len(target.rstrip()),
    )


_WORDS = re.compile(r"[^\W\d_]+|\d+")
_PARAGRAPH_BREAK = re.compile(r"(?:\r?\n)[ \t]*(?:\r?\n)(?:[ \t]*\r?\n)*")
_BLOCK_CHARS = 1_800
_MAX_BLOCK_CHARS = 3_000
_RANKED_BLOCKS = 7


def blocks(source: str) -> list[SourceSpan]:
    spans: list[SourceSpan] = []
    start = 0
    for gap in _PARAGRAPH_BREAK.finditer(source):
        if gap.end() - start >= _BLOCK_CHARS:
            spans.append(SourceSpan(start=start, end=gap.end()))
            start = gap.end()
    if start < len(source):
        spans.append(SourceSpan(start=start, end=len(source)))
    # A transcript or a pasted table can lack paragraph breaks.
    return [
        SourceSpan(start=start, end=min(start + _MAX_BLOCK_CHARS, span.end))
        for span in spans
        for start in range(span.start, span.end, _MAX_BLOCK_CHARS)
    ]


def select_source(source: str, request: WritingRequest, target: SourceSpan | None) -> SourceUse:
    if request.context_mode == "full":
        return SourceUse(
            mode="full", source_chars=len(source), spans=(SourceSpan(start=0, end=len(source)),)
        )

    candidates = blocks(source)
    query = set(_WORDS.findall(request.prompt.casefold()))
    matches = [
        set(_WORDS.findall(source[span.start : span.end].casefold())) & query for span in candidates
    ]
    occurrence = Counter(term for terms in matches for term in terms)
    scores = [sum(1 / occurrence[term] for term in sorted(terms)) for terms in matches]
    selected = set(
        sorted(range(len(candidates)), key=scores.__getitem__, reverse=True)[:_RANKED_BLOCKS]
    )
    if request.task == "continue":
        selected.add(len(candidates) - 1)
    if target is not None:
        for index, block in enumerate(candidates):
            if block.end > target.start and block.start < target.end:
                selected.update(range(max(0, index - 1), min(len(candidates), index + 2)))

    return SourceUse(
        mode="selective",
        source_chars=len(source),
        spans=tuple(candidates[index] for index in sorted(selected)),
    )


def prepare_document(request: WritingRequest) -> Document:
    source = request.source
    references = request.references
    target = target_span(source, request.target) if source and request.target else None
    instructions = (
        "Use the source as context. Return only the replacement for the excerpt below. "
        "Its surrounding text is locked."
    )
    assignment = f"Assignment\n\n{request.prompt}"
    if request.task is not None:
        assignment += "\n\n" + TASK_PROMPTS_V1[request.task]
    if request.context_mode == "references":
        assert source is not None and references is not None and target is not None
        use = SourceUse(
            mode="references", source_chars=len(source), spans=(), reference_chars=len(references)
        )
        return Document(
            f"Source material\n\n{references}\n\nEnd of source material"
            "\n\nExcerpt to replace\n\n[Replacement goes here.]"
            f"\n\n{assignment}\n\n"
            "Use the source as context. Return only the replacement for the indicated excerpt. "
            "Its surrounding text is locked.",
            use,
            target,
        )
    use = select_source(source, request, target) if source else None
    if use is None and request.task is None and not references:
        return Document(request.prompt, None, None)

    parts: list[str] = []
    if source and use:
        if use.mode == "full":
            parts.append(f"Source material\n\n{source}\n\nEnd of source material")
        else:
            excerpts = [
                f"Source excerpt {number}\n\n{source[span.start : span.end]}"
                for number, span in enumerate(use.spans, start=1)
            ]
            parts.append("\n\n".join(excerpts) + "\n\nEnd of source excerpts")
    if references:
        parts.append(f"Reference material\n\n{references}\n\nEnd of reference material")
        if use is None:
            use = SourceUse(mode="full", source_chars=0, spans=(), reference_chars=len(references))
        else:
            use = use.model_copy(update={"reference_chars": len(references)})
    parts.append(assignment)
    if target is None:
        parts.append("Return only the requested prose.")
    else:
        assert source is not None
        parts.extend(
            (
                instructions,
                f"Excerpt to replace\n\n{source[target.start : target.end]}",
            )
        )
    return Document("\n\n".join(parts), use, target)
