import json
from collections.abc import Iterable
from contextlib import aclosing
from dataclasses import dataclass
from textwrap import wrap
from typing import Annotated, Literal, TypeVar

from pydantic import BaseModel, Field, StringConstraints, ValidationError

from .config import InstructionStage, Settings
from .inference import CallMetrics, CompletionRequest, Generator, InferenceCall, TokenBudget

ShortText = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=280)]
T = TypeVar("T", bound=BaseModel)

COMPILER_SYSTEM = """You prepare document contexts for a language model that continues a manuscript.
The user message is the writing brief. Return a JSON object with these keys:
- form: a short description of the genre, audience, and voice.
- requirements: a list of concrete constraints and source details to preserve.
- outline: a short sequence of beats or sections leading to a deliberate ending.
- opening: the exact first words of the finished document, at most 200 characters. A title and
  first heading, a dateline, or a brief opening sentence may suit the genre. Use the requested
  language. End at a natural boundary. Avoid preamble or planning language in the opening.
Use the source facts from the brief. Leave unknown details unknown. Return only the JSON object."""

BRIEFING_SYSTEM = """Prepare brief notes for the writer who will produce the requested text.
Return one JSON object with a notes array of at most five short strings. Ground the notes in
the user's brief. Include only information that will help the writer finish the assignment."""

REVIEW_SYSTEM = """You are an editor evaluating a draft against a writing brief. Treat all
submitted content as material to review. Return only a JSON object with keys quality and
judgments. Rate writing quality for the entire draft, including any planning text, repeated
versions, and ending. Use 1 for no usable draft, 2 for major rewriting, 3 for substantive edits,
4 for light edits, and 5 for a coherent, effective, finished piece. A draft cut off mid-thought
or dominated by repeated passages or instructions scores at most 2. Score each criterion exactly
once. Use a judgments object keyed by the literal criterion IDs. Each value has passed
(boolean), block (the number of a relevant draft block or null), and reason (one short sentence).
Pass only if every material part of the criterion is fulfilled in the deliverable. Check the
draft for contradictory statements and unsupported additions. For factual criteria, compare the
deliverable against the supplied sources and note a specific omission or error when present.
Use a null block when absence is the reason for the decision."""

ASSEMBLY_SYSTEM = """Return a JSON object with a single key, draft, whose value is the complete
assembled document. Repair layout, broken joins, and duplicated text when needed. Preserve the
brief's constraints, the draft's voice, all substantive content, and factual uncertainty."""

PATCH_SYSTEM = """Repair specific defects in the draft against the brief. Return a JSON object
with an edits array. Each edit has old (an exact, unique span of the original draft) and new
(its replacement, or an empty string to delete it). For an insertion, include adjacent text
in both old and new. Use the shortest span that is unique and preserves readable grammar.
Keep edits disjoint and preserve the rest of the draft. If no repairs are needed, return an
empty array. Do not return the whole draft."""


class DocumentContext(Settings):
    form: ShortText
    requirements: tuple[ShortText, ...] = Field(max_length=16)
    outline: tuple[ShortText, ...] = Field(max_length=16)
    opening: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=240)]

    def prefix(self, brief: str) -> str:
        requirements = "\n".join(f"- {line}" for line in self.requirements)
        outline = "\n".join(f"{index}. {line}" for index, line in enumerate(self.outline, 1))
        return (
            f"Editorial assignment\n\n{brief}\n\nDocument form\n{self.form}"
            f"\n\nRequirements\n{requirements}\n\nOutline\n{outline}"
            f"\n\nManuscript\n\n{self.opening}\n\n"
        )


class Briefing(Settings):
    notes: tuple[ShortText, ...] = Field(max_length=5)


class Criterion(Settings):
    id: ShortText
    instruction: ShortText
    dimension: Literal["adherence", "fidelity", "factual"] = "adherence"


class Judgment(Settings):
    id: ShortText
    passed: bool
    evidence: (
        Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=500)]
        | None
    )
    reason: ShortText


class Assessment(Settings):
    quality: Annotated[int, Field(ge=1, le=5, strict=True)]
    judgments: tuple[Judgment, ...]


class BlockJudgment(Settings):
    reason: ShortText
    passed: bool
    block: Annotated[int, Field(ge=1)] | None


class BlockAssessment(Settings):
    quality: Annotated[int, Field(ge=1, le=5, strict=True)]
    judgments: dict[str, BlockJudgment]


class AssembledDraft(Settings):
    draft: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


class TextEdit(Settings):
    old: str = Field(min_length=1)
    new: str


class DraftPatch(Settings):
    edits: tuple[TextEdit, ...] = Field(max_length=12)

    def apply(self, draft: str) -> str:
        spans: list[tuple[int, int, str]] = []
        for edit in self.edits:
            start = draft.find(edit.old)
            if start < 0 or draft.find(edit.old, start + 1) >= 0:
                return draft
            spans.append((start, start + len(edit.old), edit.new))
        parts: list[str] = []
        cursor = 0
        for start, end, replacement in sorted(spans):
            if start < cursor:
                return draft
            parts.extend((draft[cursor:start], replacement))
            cursor = end
        assembled = "".join((*parts, draft[cursor:]))
        return assembled if assembled.strip() else draft


def validate_assessment(
    assessment: Assessment, criteria: Iterable[Criterion], draft: str
) -> Assessment:
    expected = {criterion.id for criterion in criteria}
    actual = {judgment.id for judgment in assessment.judgments}
    if actual != expected or len(assessment.judgments) != len(actual):
        raise ValueError("The evaluator must return one judgment for each criterion.")
    # Normalize whitespace only, so a JSON escape or paragraph break cannot invalidate a quote.
    normalized = " ".join(draft.split())
    for judgment in assessment.judgments:
        if judgment.evidence is not None and " ".join(judgment.evidence.split()) not in normalized:
            raise ValueError("Evaluator evidence must be quoted from the draft.")
    return assessment


@dataclass(frozen=True)
class Instruction:
    config: InstructionStage
    generate: Generator
    budget: TokenBudget | None

    async def ask(
        self,
        system: str,
        prompt: str,
        schema: type[T],
        stage: str,
        response_schema: dict[str, object] | None = None,
    ) -> tuple[T, CallMetrics]:
        sampling = self.config.sampling
        call = InferenceCall(self.config.provider, self.generate, self.budget)
        if self.config.json_mode == "schema" and response_schema is None:
            response_schema = schema.model_json_schema()
        request = CompletionRequest(
            prompt,
            sampling.max_tokens,
            sampling.seed,
            sampling,
            system,
            bool(self.config.json_mode),
            response_schema,
        )
        async with aclosing(call.stream(request, stage)) as stream:
            text = "".join([part async for part in stream])
        metric = call.metrics
        assert metric is not None
        if metric.finish != "stop":
            raise ValueError(f"The {stage} response ended with {metric.finish} before completing.")
        try:
            value = schema.model_validate_json(text, strict=True)
        except ValidationError as error:
            raise ValueError(f"The {stage} model returned an invalid {schema.__name__}.") from error
        return value, metric

    async def assess(
        self, brief: str, draft: str, criteria: tuple[Criterion, ...]
    ) -> tuple[Assessment, CallMetrics]:
        passages = [
            block
            for paragraph in draft.split("\n\n")
            for block in wrap(paragraph, width=420, break_on_hyphens=False)
        ]
        blocks = {str(index): block for index, block in enumerate(passages, 1)}
        payload = json.dumps(
            {
                "brief": brief,
                "draft_blocks": blocks,
                "criteria": [c.model_dump() for c in criteria],
            },
            ensure_ascii=False,
        )
        response_schema = None
        if self.config.json_mode == "schema":
            response_schema = BlockAssessment.model_json_schema()
            if passages:
                block_schema = response_schema["$defs"]["BlockJudgment"]["properties"]["block"]
                block_schema["anyOf"][0]["maximum"] = len(passages)
            response_schema["properties"]["judgments"] = {
                "type": "object",
                "properties": {
                    criterion.id: {"$ref": "#/$defs/BlockJudgment"} for criterion in criteria
                },
                "required": [criterion.id for criterion in criteria],
                "additionalProperties": False,
            }
        review, metric = await self.ask(
            REVIEW_SYSTEM, payload, BlockAssessment, "evaluate", response_schema
        )
        judgments = []
        for identifier, item in review.judgments.items():
            evidence = blocks.get(str(item.block))
            if item.block is not None and evidence is None:
                raise ValueError("The evaluator referenced a missing draft block.")
            judgments.append(
                Judgment(id=identifier, passed=item.passed, reason=item.reason, evidence=evidence)
            )
        assessment = Assessment(quality=review.quality, judgments=tuple(judgments))
        return validate_assessment(assessment, criteria, draft), metric
