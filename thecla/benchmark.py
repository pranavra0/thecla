"""Run matched writing trials and join reviews or detector audits by document ID."""

import argparse
import asyncio
import json
from collections.abc import Iterable, Sequence
from contextlib import AsyncExitStack, aclosing
from pathlib import Path
from random import Random
from statistics import mean
from typing import Annotated, Literal, TypeVar

from openai import APIError, AsyncOpenAI
from pydantic import Field, TypeAdapter

from .config import PipelineConfig, Settings, load_config
from .inference import open_client, openai_generator
from .pipeline import (
    DISCLOSURE,
    Assembled,
    Brief,
    Completed,
    Metrics,
    Text,
    WritingRequest,
    build_pipeline,
)

T = TypeVar("T")

NonEmpty = Annotated[str, Field(min_length=1)]
Rating = Annotated[int, Field(ge=1, le=5)]


class Case(Settings):
    id: NonEmpty
    domain: NonEmpty
    prompt: Brief
    required: tuple[NonEmpty, ...] = ()
    forbidden: tuple[NonEmpty, ...] = ()
    min_words: int | None = Field(default=None, ge=1)
    max_words: int | None = Field(default=None, ge=1)


class Control(Settings):
    id: NonEmpty
    case_id: NonEmpty
    group: NonEmpty
    authorship: Literal["human", "ai"]
    source: NonEmpty
    text: NonEmpty
    metrics: Metrics | None = None


class Dataset(Settings):
    cases: tuple[Case, ...] = Field(min_length=1)
    controls: tuple[Control, ...] = ()


class Result(Settings):
    id: str
    case_id: str
    domain: str
    group: str
    authorship: Literal["human", "ai"] = "ai"
    disclosure: str = DISCLOSURE
    source: str | None = None
    seed: int | None = None
    text: str = ""
    words: int = 0
    checks: dict[str, bool] = Field(default_factory=dict)
    metrics: Metrics | None = None
    error: str | None = None


class Review(Settings):
    id: str
    quality: Rating
    adherence: Rating


class Prediction(Settings):
    id: str
    detector: NonEmpty
    version: NonEmpty
    flagged: bool


class VariantSummary(Settings):
    runs: int
    failed: int
    reviewed: int
    quality_1_to_5: float | None
    adherence_1_to_5: float | None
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


class DetectorCohort(Settings):
    detector: str
    version: str
    domain: str
    group: str
    authorship: Literal["human", "ai"]
    tested: int
    eligible: int
    flagged: int
    metric: Literal["false_negative_rate", "false_positive_rate"]
    error_rate: float


class Summary(Settings):
    variants: dict[str, VariantSummary]
    detector_audit: list[DetectorCohort]


def read_jsonl(path: Path, schema: TypeAdapter[T]) -> list[T]:
    with path.open(encoding="utf-8") as file:
        return [schema.validate_json(line) for line in file if line.strip()]


def write_jsonl(path: Path, rows: Iterable[Settings | dict[str, str]]) -> None:
    with path.open("x", encoding="utf-8") as file:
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
    return checks


async def trial(
    case: Case, config: PipelineConfig, pipeline_id: str, client: AsyncOpenAI
) -> Result:
    pipeline = build_pipeline(config, openai_generator(client, config.provider))
    request = WritingRequest(prompt=case.prompt)
    text_parts: list[str] = []
    metrics = None
    error = None
    async with aclosing(pipeline.run(request)) as stream:
        try:
            async for event in stream:
                if isinstance(event, Text):
                    text_parts.append(event.text)
                elif isinstance(event, Assembled):
                    text_parts = [event.text]
                elif isinstance(event, Completed):
                    metrics = event.metrics
        except APIError as failure:
            error = type(failure).__name__
        except ValueError as failure:
            error = str(failure)
    draft = "".join(text_parts)
    words = len(draft.split())
    return Result(
        id=pipeline_id,
        case_id=case.id,
        domain=case.domain,
        group=config.name,
        seed=config.sampling.seed,
        text=draft,
        words=words,
        checks=check_case(case, draft, words) if error is None else {},
        metrics=metrics,
        error=error,
    )


def average(values: Iterable[float | int | None]) -> float | None:
    observed = [value for value in values if value is not None]
    return mean(observed) if observed else None


async def run(
    dataset: Dataset, configs: Sequence[PipelineConfig], seeds: Sequence[int], out: Path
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
    plans = [
        (
            case,
            config.model_copy(
                update={"sampling": config.sampling.model_copy(update={"seed": seed})}
            ),
        )
        for case, config, seed in plans
    ]

    out.mkdir(parents=True, exist_ok=False)
    (out / "manifest.json").write_text(
        json.dumps(
            {
                "dataset": dataset.model_dump(mode="json"),
                "seeds": list(seeds),
                "configs": [config.model_dump(mode="json") for config in configs],
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    results: list[Result] = []
    async with AsyncExitStack() as stack:
        clients = {
            config.name: await stack.enter_async_context(open_client(config.provider))
            for config in configs
        }
        with (out / "results.jsonl").open("x", encoding="utf-8") as file:
            for index, (case, config) in enumerate(plans):
                row = await trial(case, config, f"trial-{index:04d}", clients[config.name])
                results.append(row)
                file.write(row.model_dump_json() + "\n")
                file.flush()
            for control in dataset.controls:
                case = cases[control.case_id]
                words = len(control.text.split())
                row = Result(
                    id=control.id,
                    case_id=case.id,
                    domain=case.domain,
                    group=control.group,
                    authorship=control.authorship,
                    disclosure=DISCLOSURE if control.authorship == "ai" else "Human-written text",
                    source=control.source,
                    text=control.text,
                    words=words,
                    checks=check_case(case, control.text, words),
                    metrics=control.metrics,
                )
                results.append(row)
                file.write(row.model_dump_json() + "\n")

    review_rows = [
        {"id": row.id, "prompt": cases[row.case_id].prompt, "text": row.text}
        for row in results
        if row.error is None
    ]
    Random(1).shuffle(review_rows)
    write_jsonl(out / "review.jsonl", review_rows)
    (out / "summary.json").write_text(
        report(results, [], []).model_dump_json(indent=2) + "\n", encoding="utf-8"
    )


def report(
    results: Sequence[Result], reviews: Sequence[Review], predictions: Sequence[Prediction]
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
        variants[group] = VariantSummary(
            runs=len(rows),
            failed=len(rows) - len(good),
            reviewed=len(scored),
            quality_1_to_5=average(row.quality for row in scored),
            adherence_1_to_5=average(row.adherence for row in scored),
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
        )

    cohorts: dict[tuple[str, str, str, str, Literal["human", "ai"]], list[bool]] = {}
    for prediction in predictions:
        row = successful[prediction.id]
        key = (prediction.detector, prediction.version, row.domain, row.group, row.authorship)
        cohorts.setdefault(key, []).append(prediction.flagged)
    detector_audit = [
        DetectorCohort(
            detector=detector,
            version=version,
            domain=domain,
            group=group,
            authorship=authorship,
            tested=len(flags),
            eligible=sum(
                (row.domain, row.group, row.authorship) == (domain, group, authorship)
                for row in successful.values()
            ),
            flagged=sum(flags),
            metric="false_negative_rate" if authorship == "ai" else "false_positive_rate",
            error_rate=mean(not flag if authorship == "ai" else flag for flag in flags),
        )
        for (detector, version, domain, group, authorship), flags in sorted(cohorts.items())
    ]
    return Summary(variants=variants, detector_audit=detector_audit)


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
    summarize = commands.add_parser("report")
    summarize.add_argument("results", type=Path)
    summarize.add_argument("--reviews", type=Path)
    summarize.add_argument("--predictions", type=Path)
    args = parser.parse_args()
    if args.command == "run":
        dataset = Dataset.model_validate_json(args.dataset.read_bytes())
        asyncio.run(
            run(dataset, [load_config(path) for path in args.configs], args.seeds, args.out)
        )
        print((args.out / "summary.json").read_text(encoding="utf-8"), end="")
    else:
        rows = read_jsonl(args.results, TypeAdapter(Result))
        reviews = read_jsonl(args.reviews, TypeAdapter(Review)) if args.reviews else []
        predictions = (
            read_jsonl(args.predictions, TypeAdapter(Prediction)) if args.predictions else []
        )
        print(report(rows, reviews, predictions).model_dump_json(indent=2))


if __name__ == "__main__":
    main()
