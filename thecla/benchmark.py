"""Run matched writing trials and join reviews or detector audits by document ID."""

import argparse
import asyncio
import json
import os
import re
import tomllib
from collections.abc import Awaitable, Callable, Iterable, Sequence
from contextlib import AsyncExitStack, aclosing
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from random import Random
from statistics import mean
from time import time
from typing import Annotated, Literal, TypeVar

from openai import APIError
from pydantic import Field, TypeAdapter, model_validator

from .config import InstructionStage, PipelineConfig, Settings, Stage, load_config
from .inference import CallMetrics, load_budget, open_client, openai_generator
from .pipeline import (
    DISCLOSURE,
    Assembled,
    Brief,
    Completed,
    Metrics,
    Pipeline,
    Text,
    WritingRequest,
    open_pipeline,
)
from .stages import Assessment, Briefing, Criterion, DocumentContext, Instruction, Judgment

T = TypeVar("T")

NonEmpty = Annotated[str, Field(min_length=1)]
Rating = Annotated[int, Field(ge=1, le=5)]


class Case(Settings):
    id: NonEmpty
    domain: NonEmpty
    task: Literal["original", "humanize", "rewrite", "edit", "style", "continue"] | None = None
    length_band: Literal["short", "long"] | None = None
    prompt: Brief
    required: tuple[NonEmpty, ...] = ()
    forbidden: tuple[NonEmpty, ...] = ()
    min_words: int | None = Field(default=None, ge=1)
    max_words: int | None = Field(default=None, ge=1)
    headings: tuple[NonEmpty, ...] = ()
    exact_counts: dict[NonEmpty, Annotated[int, Field(ge=0)]] = Field(default_factory=dict)
    criteria: tuple[Criterion, ...] = Field(default=(), max_length=24)

    @model_validator(mode="after")
    def valid_rubric(self) -> "Case":
        if (
            self.min_words is not None
            and self.max_words is not None
            and self.min_words > self.max_words
        ):
            raise ValueError("Minimum word count cannot exceed the maximum.")
        if len({criterion.id for criterion in self.criteria}) != len(self.criteria):
            raise ValueError("Case criteria must have unique IDs.")
        return self


Authorship = Literal["human", "ai", "mixed"]


class Control(Settings):
    id: NonEmpty
    case_id: NonEmpty
    group: NonEmpty
    authorship: Authorship
    source: NonEmpty
    text: NonEmpty
    metrics: Metrics | None = None
    review: bool = True


class Dataset(Settings):
    cases: tuple[Case, ...] = Field(min_length=1)
    controls: tuple[Control, ...] = ()


class Result(Settings):
    id: str
    case_id: str
    domain: str
    group: str
    authorship: Authorship = "ai"
    disclosure: str = DISCLOSURE
    source: str | None = None
    seed: int | None = None
    text: str = ""
    words: int = 0
    checks: dict[str, bool] = Field(default_factory=dict)
    metrics: Metrics | None = None
    document_context: DocumentContext | None = None
    briefing: Briefing | None = None
    assessment: Assessment | None = None
    started_unix_s: float | None = None
    finished_unix_s: float | None = None
    error: str | None = None


class Review(Settings):
    id: str
    quality: Rating
    adherence: Rating | None = None
    adherence_fraction: float | None = Field(default=None, ge=0, le=1)
    factual_fraction: float | None = Field(default=None, ge=0, le=1)
    judgments: tuple[Judgment, ...] = ()
    inference: CallMetrics | None = None
    reviewer: str | None = None


class Prediction(Settings):
    id: str
    detector: NonEmpty
    version: NonEmpty
    flagged: bool | None
    score: float | None = Field(default=None, ge=0, le=1)
    text_sha256: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")


class DetectorProtocol(Settings):
    detector: NonEmpty
    version: NonEmpty
    rule: NonEmpty
    min_words: int = Field(ge=1)


class StageSummary(Settings):
    observed_documents: int
    calls: int
    mean_ms: float | None
    mean_inference_ms: float | None
    mean_first_text_ms: float | None
    mean_input_tokens: float | None
    mean_output_tokens: float | None
    mean_estimated_usd: float | None


class VariantSummary(Settings):
    runs: int
    failed: int
    reviewed: int
    quality_1_to_5: float | None
    adherence_1_to_5: float | None
    semantic_adherence_fraction: float | None
    factual_accuracy_fraction: float | None
    checked: int
    all_checks_pass_rate: float | None
    mean_words: float | None
    mean_calls: float | None
    mean_first_text_ms: float | None
    mean_generation_ms: float | None
    mean_total_ms: float | None
    usage_measured: int
    mean_input_tokens: float | None
    mean_output_tokens: float | None
    cost_measured: int
    mean_estimated_usd: float | None
    stages: dict[Stage, StageSummary]


class DetectorCohort(Settings):
    detector: str
    version: str
    domain: str
    group: str
    authorship: Authorship
    tested: int
    eligible: int
    flagged: int
    metric: Literal["false_negative_rate", "false_positive_rate", "flag_rate"]
    error_rate: float | None


class Summary(Settings):
    variants: dict[str, VariantSummary]
    detector_audit: list[DetectorCohort]
    detector_protocols: Sequence[DetectorProtocol]


def read_jsonl(path: Path, schema: TypeAdapter[T]) -> list[T]:
    with path.open(encoding="utf-8") as file:
        return [schema.validate_json(line) for line in file if line.strip()]


def write_jsonl(
    path: Path, rows: Iterable[Settings | dict[str, object]], *, replace_existing: bool = False
) -> None:
    with path.open("w" if replace_existing else "x", encoding="utf-8") as file:
        for row in rows:
            line = row.model_dump_json() if isinstance(row, Settings) else json.dumps(row)
            file.write(line + "\n")


def check_case(case: Case, draft: str, words: int) -> dict[str, bool]:
    checks = {f"contains {text!r}": text in draft for text in case.required}
    checks.update({f"omits {text!r}": text not in draft for text in case.forbidden})
    if case.min_words is not None:
        checks["min_words"] = words >= case.min_words
    if case.max_words is not None:
        checks["max_words"] = words <= case.max_words
    for phrase, count in case.exact_counts.items():
        pattern = rf"(?<!\w){re.escape(phrase)}(?!\w)"
        checks[f"{phrase!r} occurs {count} times"] = (
            len(re.findall(pattern, draft, re.IGNORECASE)) == count
        )
    if case.headings:
        headings = set(case.headings)
        lines = [
            line.strip().lstrip("#").strip().strip("*_").strip() for line in draft.splitlines()
        ]
        checks["headings appear once in order"] = (
            tuple(line for line in lines if line in headings) == case.headings
        )
    return checks


async def trial(
    case: Case, pipeline: Pipeline, pipeline_id: str, *, include_criteria: bool = True
) -> Result:
    config = pipeline.config
    request = WritingRequest(prompt=case.prompt, criteria=case.criteria if include_criteria else ())
    text_parts: list[str] = []
    metrics = None
    document_context = None
    briefing = None
    assessment = None
    error = None
    started = time()
    async with aclosing(pipeline.run(request)) as stream:
        try:
            async for event in stream:
                if isinstance(event, Text):
                    text_parts.append(event.text)
                elif isinstance(event, Assembled):
                    text_parts = [event.text]
                elif isinstance(event, Completed):
                    metrics = event.metrics
                    document_context = event.document_context
                    briefing = event.briefing
                    assessment = (
                        event.evaluation if isinstance(event.evaluation, Assessment) else None
                    )
        except APIError as failure:
            status = getattr(failure, "status_code", None)
            error = (
                f"{type(failure).__name__} (HTTP {status})" if status else type(failure).__name__
            )
        except ValueError as failure:
            error = str(failure)
    draft = "".join(text_parts)
    if error is None and (metrics is None or not draft.strip()):
        error = "The pipeline did not complete with a nonempty draft."
    words = len(draft.split())
    return Result(
        id=pipeline_id,
        case_id=case.id,
        domain=case.domain,
        group=config.name,
        source=config.provider.model,
        seed=config.sampling.seed,
        text=draft,
        words=words,
        checks=check_case(case, draft, words) if error is None else {},
        metrics=metrics,
        document_context=document_context,
        briefing=briefing,
        assessment=assessment,
        started_unix_s=started,
        finished_unix_s=time(),
        error=error,
    )


def average(values: Iterable[float | int | None]) -> float | None:
    observed = [value for value in values if value is not None]
    return mean(observed) if observed else None


def completed_trials(
    path: Path, expected: Sequence[tuple[str, Case, PipelineConfig]], controls: Sequence[Result]
) -> list[Result]:
    """Read durable rows in plan order. An incomplete trailing write is retried."""
    if not path.exists():
        return []
    payload = path.read_bytes()
    end = payload.rfind(b"\n") + 1
    rows = [Result.model_validate_json(line) for line in payload[:end].splitlines()]
    saved_controls = rows[len(expected) :]
    if saved_controls != list(controls[: len(saved_controls)]) or any(
        (row.id, row.case_id, row.group, row.source, row.seed, row.authorship)
        != (identifier, case.id, config.name, config.provider.model, config.sampling.seed, "ai")
        for row, (identifier, case, config) in zip(rows, expected, strict=False)
    ):
        raise ValueError("Saved trials do not match the benchmark plan in order.")
    if end < len(payload):
        with path.open("r+b") as file:
            file.truncate(end)
    return rows


async def run(
    dataset: Dataset,
    configs: Sequence[PipelineConfig],
    seeds: Sequence[int],
    out: Path,
    *,
    include_criteria: bool = True,
    pause_s: float = 0,
    resume: bool = False,
    before_trial: Callable[[], Awaitable[None]] | None = None,
) -> None:
    cases = {case.id: case for case in dataset.cases}
    groups = {config.name for config in configs}
    ids = [control.id for control in dataset.controls]
    if len(cases) != len(dataset.cases) or len(groups) != len(configs):
        raise ValueError("Case IDs and pipeline names must each be unique.")
    if len(set(seeds)) != len(seeds):
        raise ValueError("Benchmark seeds must be unique.")
    if len(set(ids)) != len(ids) or any(identifier.startswith("trial-") for identifier in ids):
        raise ValueError("Control IDs must be unique and cannot start with 'trial-'.")
    if any(control.case_id not in cases or control.group in groups for control in dataset.controls):
        raise ValueError("Controls require a known case and a group distinct from pipeline names.")

    plans = [(case, config, seed) for case in dataset.cases for config in configs for seed in seeds]
    Random(0).shuffle(plans)
    trials = [
        (
            f"trial-{index:04d}",
            case,
            config.model_copy(
                update={"sampling": config.sampling.model_copy(update={"seed": seed})}
            ),
        )
        for index, (case, config, seed) in enumerate(plans)
    ]

    manifest = {
        "dataset": dataset.model_dump(mode="json"),
        "seeds": list(seeds),
        "configs": [config.model_dump(mode="json") for config in configs],
        "include_criteria": include_criteria,
        "pause_s": pause_s,
    }
    manifest_path = out / "manifest.json"
    journal = out / "results.jsonl"
    disclosure = {
        "ai": DISCLOSURE,
        "human": "Human-written text",
        "mixed": "Human and AI-written text",
    }
    controls = []
    for control in dataset.controls:
        case = cases[control.case_id]
        words = len(control.text.split())
        controls.append(
            Result(
                id=control.id,
                case_id=case.id,
                domain=case.domain,
                group=control.group,
                authorship=control.authorship,
                disclosure=disclosure[control.authorship],
                source=control.source,
                text=control.text,
                words=words,
                checks=check_case(case, control.text, words) if control.review else {},
                metrics=control.metrics,
            )
        )
    if resume:
        if json.loads(manifest_path.read_text("utf-8")) != manifest:
            raise ValueError("Benchmark settings do not match the saved manifest.")
        results = completed_trials(journal, trials, controls)
    else:
        out.mkdir(parents=True, exist_ok=False)
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        results = []
    async with AsyncExitStack() as stack:
        pending = trials[len(results) :]
        pending_names = {config.name for _, _, config in pending}
        pipelines = {
            config.name: await stack.enter_async_context(open_pipeline(config))
            for config in configs
            if config.name in pending_names
        }
        with journal.open("a" if resume else "x", encoding="utf-8") as file:
            for identifier, case, config in pending:
                if results and pause_s:
                    await asyncio.sleep(pause_s)
                if before_trial is not None:
                    await before_trial()
                pipeline = replace(pipelines[config.name], config=config)
                row = await trial(case, pipeline, identifier, include_criteria=include_criteria)
                results.append(row)
                file.write(row.model_dump_json() + "\n")
                file.flush()
                os.fsync(file.fileno())
            for control_row in controls[len(results) - len(trials) :]:
                results.append(control_row)
                file.write(control_row.model_dump_json() + "\n")
            file.flush()
            os.fsync(file.fileno())

    audit_only = {control.id for control in dataset.controls if not control.review}
    review_rows: list[dict[str, object]] = [
        {
            "id": row.id,
            "prompt": cases[row.case_id].prompt,
            "text": row.text,
            "criteria": [criterion.model_dump() for criterion in cases[row.case_id].criteria],
        }
        for row in results
        if row.error is None and row.id not in audit_only
    ]
    Random(1).shuffle(review_rows)
    write_jsonl(out / "review.jsonl", review_rows, replace_existing=resume)
    (out / "summary.json").write_text(
        report(results, [], []).model_dump_json(indent=2) + "\n", encoding="utf-8"
    )


def report(
    results: Sequence[Result],
    reviews: Sequence[Review],
    predictions: Sequence[Prediction],
    protocols: Sequence[DetectorProtocol] = (),
) -> Summary:
    if len({row.id for row in results}) != len(results):
        raise ValueError("Result IDs must be unique.")
    successful = {row.id: row for row in results if row.error is None}
    ratings = {row.id: row for row in reviews}
    prediction_keys = {(row.id, row.detector, row.version) for row in predictions}
    if len(ratings) != len(reviews) or len(prediction_keys) != len(predictions):
        raise ValueError(
            "Reviews and detector predictions must be unique per document and version."
        )
    if (ratings.keys() | {row.id for row in predictions}) - successful.keys():
        raise ValueError("A review or prediction references a missing or failed document.")

    variants: dict[str, VariantSummary] = {}
    for group in sorted({row.group for row in results}):
        rows = [row for row in results if row.group == group]
        good = [row for row in rows if row.error is None]
        scored = [ratings[row.id] for row in good if row.id in ratings]
        measured = [row.metrics for row in good if row.metrics is not None]
        checked = [all(row.checks.values()) for row in good if row.checks]
        stages: dict[Stage, StageSummary] = {}
        for stage in dict.fromkeys(stage.stage for row in measured for stage in row.stages):
            observations = [item for row in measured for item in row.stages if item.stage == stage]
            calls = [call for item in observations for call in item.inference]
            stages[stage] = StageSummary(
                observed_documents=len(observations),
                calls=len(calls),
                mean_ms=average(item.elapsed_ms for item in observations),
                mean_inference_ms=average(call.elapsed_ms for call in calls),
                mean_first_text_ms=average(call.first_text_ms for call in calls),
                mean_input_tokens=average(call.input_tokens for call in calls),
                mean_output_tokens=average(call.output_tokens for call in calls),
                mean_estimated_usd=average(call.estimated_usd for call in calls),
            )
        variants[group] = VariantSummary(
            runs=len(rows),
            failed=len(rows) - len(good),
            reviewed=len(scored),
            quality_1_to_5=average(row.quality for row in scored),
            adherence_1_to_5=average(row.adherence for row in scored),
            semantic_adherence_fraction=average(row.adherence_fraction for row in scored),
            factual_accuracy_fraction=average(row.factual_fraction for row in scored),
            checked=len(checked),
            all_checks_pass_rate=average(checked),
            mean_words=average(row.words for row in good),
            mean_calls=average(row.calls for row in measured),
            mean_first_text_ms=average(row.first_text_ms for row in measured),
            mean_generation_ms=average(row.generation_ms for row in measured),
            mean_total_ms=average(row.total_ms for row in measured),
            usage_measured=sum(row.input_tokens is not None for row in measured),
            mean_input_tokens=average(row.input_tokens for row in measured),
            mean_output_tokens=average(row.output_tokens for row in measured),
            cost_measured=sum(row.estimated_usd is not None for row in measured),
            mean_estimated_usd=average(row.estimated_usd for row in measured),
            stages=stages,
        )

    rules = {(item.detector, item.version): item.min_words for item in protocols}
    if len(rules) != len(protocols):
        raise ValueError("Declare each detector protocol once per version.")
    versions = sorted(set(rules) | {(p.detector, p.version) for p in predictions})
    flags_by_id = {(p.detector, p.version, p.id): p.flagged for p in predictions}
    cohorts: list[DetectorCohort] = []
    for prediction in predictions:
        if (
            prediction.text_sha256 is not None
            and prediction.text_sha256
            != sha256(successful[prediction.id].text.encode()).hexdigest()
        ):
            raise ValueError("A detector prediction references different document text.")
        if prediction.flagged is not None and successful[prediction.id].words < rules.get(
            (prediction.detector, prediction.version), 0
        ):
            raise ValueError("A detector prediction is below its declared minimum word length.")
    for detector, version in versions:
        groups: dict[tuple[str, str, Authorship], list[Result]] = {}
        for row in successful.values():
            if row.words >= rules.get((detector, version), 0):
                groups.setdefault((row.domain, row.group, row.authorship), []).append(row)
        for (domain, group, authorship), rows in sorted(groups.items()):
            flags = [
                flag
                for row in rows
                if (flag := flags_by_id.get((detector, version, row.id))) is not None
            ]
            if not flags and (detector, version) not in rules:
                continue
            cohorts.append(
                DetectorCohort(
                    detector=detector,
                    version=version,
                    domain=domain,
                    group=group,
                    authorship=authorship,
                    tested=len(flags),
                    eligible=len(rows),
                    flagged=sum(flags),
                    metric={
                        "ai": "false_negative_rate",
                        "human": "false_positive_rate",
                        "mixed": "flag_rate",
                    }[authorship],
                    error_rate=average(not flag if authorship == "ai" else flag for flag in flags),
                )
            )
    return Summary(variants=variants, detector_audit=cohorts, detector_protocols=protocols)


class ReviewDraft(Settings):
    id: str
    prompt: str
    text: str
    criteria: tuple[Criterion, ...] = ()


async def judge(drafts: Sequence[ReviewDraft], config: InstructionStage, out: Path) -> None:
    async with open_client(config.provider) as client:
        instruction = Instruction(
            config, openai_generator(client, config.provider), load_budget(config.provider)
        )
        with out.open("x", encoding="utf-8") as file:
            for row in drafts:
                criteria = row.criteria or (
                    Criterion(id="brief", instruction="Satisfy all material requirements."),
                )
                try:
                    assessment, metric = await instruction.assess(row.prompt, row.text, criteria)
                except (APIError, ValueError) as error:
                    failure = str(error) if isinstance(error, ValueError) else type(error).__name__
                    print(f"{row.id}: {failure}")
                    continue
                dimensions = {criterion.id: criterion.dimension for criterion in criteria}
                review = Review(
                    id=row.id,
                    quality=assessment.quality,
                    adherence_fraction=average(
                        item.passed
                        for item in assessment.judgments
                        if dimensions[item.id] == "adherence"
                    ),
                    factual_fraction=average(
                        item.passed
                        for item in assessment.judgments
                        if dimensions[item.id] == "factual"
                    ),
                    judgments=assessment.judgments,
                    inference=metric,
                    reviewer=config.provider.model,
                )
                file.write(review.model_dump_json() + "\n")
                file.flush()
                os.fsync(file.fileno())


def seed_arg(value: str) -> int:
    seed = int(value)
    if not 0 <= seed < 2**31:
        raise argparse.ArgumentTypeError("seed must be in [0, 2^31)")
    return seed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    execute = commands.add_parser("run")
    execute.add_argument("dataset", type=Path)
    execute.add_argument("configs", type=Path, nargs="+")
    execute.add_argument("--seeds", type=seed_arg, nargs="+", default=[41])
    execute.add_argument("--out", type=Path, required=True)
    execute.add_argument("--controls", type=Path)
    execute.add_argument("--resume", action="store_true")
    evaluate = commands.add_parser("judge")
    evaluate.add_argument("drafts", type=Path)
    evaluate.add_argument("config", type=Path)
    evaluate.add_argument("--out", type=Path, required=True)
    summarize = commands.add_parser("report")
    summarize.add_argument("results", type=Path)
    summarize.add_argument("--reviews", type=Path)
    summarize.add_argument("--predictions", type=Path)
    summarize.add_argument("--detectors", type=Path)
    args = parser.parse_args()
    if args.command == "run":
        dataset = Dataset.model_validate_json(args.dataset.read_bytes())
        if args.controls:
            controls = TypeAdapter(tuple[Control, ...]).validate_json(args.controls.read_bytes())
            dataset = dataset.model_copy(update={"controls": dataset.controls + controls})
        asyncio.run(
            run(
                dataset,
                [load_config(path) for path in args.configs],
                args.seeds,
                args.out,
                resume=args.resume,
            )
        )
        print((args.out / "summary.json").read_text(encoding="utf-8"), end="")
    elif args.command == "judge":
        drafts = read_jsonl(args.drafts, TypeAdapter(ReviewDraft))
        config = InstructionStage.model_validate(tomllib.loads(args.config.read_text("utf-8")))
        asyncio.run(judge(drafts, config, args.out))
    else:
        rows = read_jsonl(args.results, TypeAdapter(Result))
        reviews = read_jsonl(args.reviews, TypeAdapter(Review)) if args.reviews else []
        predictions = (
            read_jsonl(args.predictions, TypeAdapter(Prediction)) if args.predictions else []
        )
        protocols = (
            read_jsonl(args.detectors, TypeAdapter(DetectorProtocol)) if args.detectors else []
        )
        print(report(rows, reviews, predictions, protocols).model_dump_json(indent=2))


if __name__ == "__main__":
    main()
