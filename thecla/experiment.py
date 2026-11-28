"""Preregister, execute, score, and retain matched prose experiments."""

import argparse
import asyncio
import json
import platform
import shutil
import subprocess
import tomllib
from datetime import UTC, datetime
from hashlib import file_digest, sha256
from math import isfinite
from os.path import expanduser, expandvars
from pathlib import Path
from typing import TypeVar

from pydantic import Field, TypeAdapter

from .benchmark import Dataset, NonEmpty, Result, check_case, read_jsonl, run, write_jsonl
from .config import InstructionStage, PipelineConfig, Settings, load_config
from .pairwise import Pair, PairKey, Vote, judge_pairs, make_pairs, reviewer_manifest
from .research_report import score_experiment

ROOT = Path(__file__).resolve().parents[1]
SUITE = ROOT / "benchmarks/research/prose-v1.toml"
TASKS = {"original", "humanize", "rewrite", "edit", "style", "continue"}
T = TypeVar("T", bound=Settings)


class Suite(Settings):
    version: NonEmpty
    development_dataset: Path = Path("development-v1.json")
    development_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    holdout_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    development_seeds: tuple[int, ...] = Field(min_length=1)
    holdout_seeds: tuple[int, ...] = Field(min_length=2)
    minimum_cases_per_task: int = Field(ge=2)
    minimum_quality_gain: float = Field(gt=0, le=0.5)
    max_latency_ratio: float = Field(ge=1)
    max_cost_ratio: float = Field(ge=1)


class Proposal(Settings):
    title: NonEmpty
    hypothesis: NonEmpty
    baseline: Path
    candidate: Path


def load_toml(path: Path, schema: type[T]) -> T:
    return schema.model_validate(tomllib.loads(path.read_text("utf-8")))


def digest(path: Path) -> str:
    with path.open("rb") as file:
        return file_digest(file, sha256).hexdigest()


def put_json(path: Path, value: object) -> None:
    with path.open("x", encoding="utf-8") as file:
        json.dump(value, file, indent=2, ensure_ascii=False)
        file.write("\n")


def get_json(path: Path):
    return json.loads(path.read_text("utf-8"))


def artifacts(directory: Path, names: tuple[str, ...]) -> dict[str, str]:
    return {name: digest(directory / name) for name in names}


def verify(directory: Path, expected: dict[str, str]) -> None:
    if artifacts(directory, tuple(expected)) != expected:
        raise ValueError(f"Artifacts changed in {directory}.")


def source_files() -> dict[str, str]:
    paths = sorted((ROOT / "thecla").rglob("*.py"))
    paths += [ROOT / "pyproject.toml", ROOT / "uv.lock"]
    paths += sorted((ROOT / "remote").glob("*.py"))
    paths += sorted((ROOT / "remote").glob("*.ipynb"))
    return {str(path.relative_to(ROOT)): digest(path) for path in paths}


def provider_assets(configs: list[PipelineConfig]) -> dict[str, str]:
    paths = set()
    for config in configs:
        providers = [config.provider, config.continuation_provider]
        providers += [item.provider for item in (config.compiler, config.assembler) if item]
        for provider in providers:
            if provider is not None and provider.revision is None:
                raise ValueError("Every research provider must declare a checkpoint revision.")
            if provider is not None and provider.context is not None:
                paths.add(Path(expanduser(expandvars(provider.context.tokenizer_file))).resolve())
    return {str(path): digest(path) for path in sorted(paths)}


def validate_dataset(dataset: Dataset, suite: Suite) -> None:
    cases = dataset.cases
    if len({case.id for case in cases}) != len(cases):
        raise ValueError("Case IDs must be unique.")
    if len({case.prompt for case in cases}) != len(cases):
        raise ValueError("Prompts must be unique.")
    for task in TASKS:
        if sum(case.task == task for case in cases) < suite.minimum_cases_per_task:
            raise ValueError(f"Insufficient coverage for {task}.")
    if {case.length_band for case in cases} != {"short", "long"}:
        raise ValueError("The suite requires short and long cases with a length band on each.")
    for case in cases:
        if not case.task or case.min_words is None or case.max_words is None:
            raise ValueError(f"{case.id} requires a task and word-count bounds.")
        dimensions = {criterion.dimension for criterion in case.criteria}
        if "adherence" not in dimensions:
            raise ValueError(f"{case.id} requires an adherence criterion.")
    if any(control.review for control in dataset.controls):
        raise ValueError("Research controls are for the independent detector audit.")


def matched_results(
    dataset: Dataset, seeds: list[int], configs: list[PipelineConfig], rows: list[Result]
) -> list[tuple[Result, Result]]:
    cases = {case.id: case for case in dataset.cases}
    keys = {
        (case_id, seed, config.name) for case_id in cases for seed in seeds for config in configs
    }
    trials = [row for row in rows if row.seed is not None]
    by_key = {(row.case_id, row.seed, row.group): row for row in trials}
    if (
        by_key.keys() != keys
        or len(by_key) != len(trials)
        or len({row.id for row in rows}) != len(rows)
    ):
        raise ValueError("Results must contain every preregistered trial exactly once.")
    for row in trials:
        words = len(row.text.split())
        expected_checks = check_case(cases[row.case_id], row.text, words) if not row.error else {}
        if row.authorship != "ai" or row.words != words or row.checks != expected_checks:
            raise ValueError(f"{row.id} does not match its recorded trial or deterministic checks.")
    return [
        (by_key[case.id, seed, configs[0].name], by_key[case.id, seed, configs[1].name])
        for case in dataset.cases
        for seed in seeds
    ]


def preregister(
    proposal_path: Path,
    out: Path,
    serving: str,
    parent: Path | None,
    private: Path | None,
    pause_s: float,
    *,
    suite_path: Path | None = None,
) -> None:
    proposal = load_toml(proposal_path, Proposal)
    suite_path = SUITE if suite_path is None else suite_path
    suite = load_toml(suite_path, Suite)
    suite_sha256 = digest(suite_path)
    configs = [load_config(proposal.baseline), load_config(proposal.candidate)]
    if configs[0].name == configs[1].name:
        raise ValueError("Use distinct baseline and candidate names.")
    if any(config.evaluator for config in configs):
        raise ValueError("Research generation uses independent evaluation.")
    if not isfinite(pause_s) or pause_s < 0:
        raise ValueError("Pause must be nonnegative.")
    source = source_files()
    tokenizer_hashes = provider_assets(configs)
    profiles = [config.model_dump(mode="json") for config in configs]
    split = "holdout" if parent else "development"
    dataset_path = private if parent else suite_path.parent / suite.development_dataset
    assert dataset_path is not None
    expected = suite.holdout_sha256 if parent else suite.development_sha256
    if digest(dataset_path) != expected:
        raise ValueError("Dataset fingerprint differs from the frozen suite.")
    dataset = Dataset.model_validate_json(dataset_path.read_bytes())
    validate_dataset(dataset, suite)
    seeds = suite.holdout_seeds if parent else suite.development_seeds
    if set(suite.development_seeds) & set(suite.holdout_seeds):
        raise ValueError("Development and holdout seeds must be disjoint.")
    if len(seeds) != len(set(seeds)) or any(not 0 <= seed < 2**31 for seed in seeds):
        raise ValueError("Seeds must be unique and in [0, 2^31).")
    parent_record = None
    if parent:
        previous = get_json(parent / "plan.json")
        screening = verified_report(parent)
        if (
            previous["split"] != "development"
            or not screening["passed"]
            or screening["plan_sha256"] != digest(parent / "plan.json")
            or previous["source"] != source
            or previous["configs"] != profiles
            or previous["serving"] != serving
            or previous["pause_s"] != pause_s
            or previous["tokenizers"] != tokenizer_hashes
            or previous["suite_sha256"] != suite_sha256
            or previous["proposal"] != proposal.model_dump(mode="json")
        ):
            raise ValueError("Confirm a passing, unchanged development experiment.")
        dev_cases = Dataset.model_validate_json((parent / "dataset.json").read_bytes()).cases
        if {case.prompt for case in dev_cases} & {case.prompt for case in dataset.cases} or {
            case.id for case in dev_cases
        } & {case.id for case in dataset.cases}:
            raise ValueError("Development and holdout cases must be disjoint.")
        parent_record = {
            "plan_sha256": digest(parent / "plan.json"),
            "report_sha256": digest(parent / "report.json"),
        }

    out.mkdir(mode=0o700 if parent else 0o755, parents=True, exist_ok=False)
    for name in source:
        target = out / "source" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, target)
    shutil.copyfile(dataset_path, out / "dataset.json")
    shutil.copyfile(suite_path, out / "suite.toml")
    put_json(
        out / "plan.json",
        {
            "created_utc": datetime.now(UTC).isoformat(),
            "split": split,
            "proposal": proposal.model_dump(mode="json"),
            "configs": profiles,
            "seeds": seeds,
            "suite_sha256": suite_sha256,
            "dataset_sha256": expected,
            "source": source,
            "tokenizers": tokenizer_hashes,
            "serving": serving,
            "pause_s": pause_s,
            "python": platform.python_version(),
            "platform": platform.platform(),
            "git_head": git_head(),
            "development": parent_record,
        },
    )
    put_json(
        out / "preregistered.json", artifacts(out, ("plan.json", "suite.toml", "dataset.json"))
    )


def git_head() -> str | None:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        # Private Kaggle input datasets may contain a source snapshot without .git.
        # Source fingerprints in the plan still identify the executable files.
        return None


async def generate(directory: Path, *, resume: bool = False) -> None:
    plan = get_json(directory / "plan.json")
    verify(directory, get_json(directory / "preregistered.json"))
    verify(directory, {"dataset.json": plan["dataset_sha256"], "suite.toml": plan["suite_sha256"]})
    if source_files() != plan["source"]:
        raise ValueError("Source differs from preregistration. Run the frozen source snapshot.")
    verify(directory / "source", plan["source"])
    dataset = Dataset.model_validate_json((directory / "dataset.json").read_bytes())
    configs = [PipelineConfig.model_validate(item) for item in plan["configs"]]
    if provider_assets(configs) != plan["tokenizers"]:
        raise ValueError("Tokenizer assets differ from the preregistration.")
    fingerprint = directory / "generation.json"
    if resume and fingerprint.exists():
        verify(directory, get_json(fingerprint))
        return
    generation = directory / "generation"
    await run(
        dataset,
        configs,
        plan["seeds"],
        generation,
        include_criteria=False,
        pause_s=plan["pause_s"],
        resume=resume and generation.exists(),
    )
    verify(ROOT, plan["source"])
    rows = read_jsonl(directory / "generation/results.jsonl", TypeAdapter(Result))
    matches = matched_results(dataset, plan["seeds"], configs, rows)
    pairs, keys = make_pairs({case.id: case for case in dataset.cases}, matches)
    write_jsonl(directory / "pairs.jsonl", pairs, replace_existing=resume)
    write_jsonl(directory / "pair-key.jsonl", keys, replace_existing=resume)
    put_json(
        fingerprint,
        artifacts(
            directory,
            (
                "plan.json",
                "preregistered.json",
                "suite.toml",
                "dataset.json",
                "generation/manifest.json",
                "generation/results.jsonl",
                "pairs.jsonl",
                "pair-key.jsonl",
            ),
        ),
    )


def evaluate_votes(directory: Path, reviews: Path, reviewer: dict) -> dict:
    generation = get_json(directory / "generation.json")
    verify(directory, generation)
    plan = get_json(directory / "plan.json")
    suite = load_toml(directory / "suite.toml", Suite)
    dataset = Dataset.model_validate_json((directory / "dataset.json").read_bytes())
    matches = matched_results(
        dataset,
        plan["seeds"],
        [PipelineConfig.model_validate(item) for item in plan["configs"]],
        read_jsonl(directory / "generation/results.jsonl", TypeAdapter(Result)),
    )
    pairs = read_jsonl(directory / "pairs.jsonl", TypeAdapter(Pair))
    keys = read_jsonl(directory / "pair-key.jsonl", TypeAdapter(PairKey))
    votes = read_jsonl(reviews, TypeAdapter(Vote))
    if reviewer["kind"] == "human":
        if not reviewer["identity"].strip() or any(vote.inference is not None for vote in votes):
            raise ValueError("Human votes require a panel identity and no model call metrics.")
    elif reviewer["kind"] == "model":
        if reviewer.get("pairs_sha256") != digest(directory / "pairs.jsonl") or reviewer.get(
            "votes_sha256"
        ) != digest(reviews):
            raise ValueError("Model votes must match their blind inputs and reviewer manifest.")
        judge = InstructionStage.model_validate(reviewer["configuration"]).provider
        if any(config["provider"]["model"] == judge.model for config in plan["configs"]):
            raise ValueError("Use a judge independent of the writer models.")
    else:
        raise ValueError("Use a human panel or a recorded model judge.")
    if plan["split"] == "holdout" and reviewer["kind"] != "human":
        raise ValueError("A holdout decision requires independent human review.")

    report = score_experiment(
        {case.id: case for case in dataset.cases},
        matches,
        pairs,
        keys,
        votes,
        minimum_quality_gain=suite.minimum_quality_gain,
        max_latency_ratio=suite.max_latency_ratio,
        max_cost_ratio=suite.max_cost_ratio,
        require_confidence=plan["split"] == "holdout",
    )
    return {
        **report,
        "split": plan["split"],
        "reviewer": reviewer,
        "votes_sha256": digest(reviews),
        "plan_sha256": digest(directory / "plan.json"),
        "generation_sha256": digest(directory / "generation.json"),
    }


def score(directory: Path, reviews: Path, human_panel: str | None) -> None:
    if (directory / "report.json").exists():
        raise ValueError("This experiment already has a report.")
    reviewer = (
        get_json(reviews.with_suffix(".reviewer.json"))
        if human_panel is None
        else {
            "kind": "human",
            "identity": human_panel,
        }
    )
    report = evaluate_votes(directory, reviews, reviewer)
    archived = directory / "votes.jsonl"
    if archived.exists():
        verify(directory, {"votes.jsonl": report["votes_sha256"]})
    else:
        with archived.open("xb") as file:
            file.write(reviews.read_bytes())
    verify(directory, {"votes.jsonl": report["votes_sha256"]})
    put_json(directory / "report.json", report)


def verified_report(directory: Path) -> dict:
    saved = get_json(directory / "report.json")
    if saved != evaluate_votes(directory, directory / "votes.jsonl", saved["reviewer"]):
        raise ValueError("The saved report differs from the reproducible score.")
    return saved


def retain(directory: Path) -> None:
    plan = get_json(directory / "plan.json")
    report = verified_report(directory)
    if plan["split"] != "holdout" or not report["passed"] or report["reviewer"]["kind"] != "human":
        raise ValueError("Retention requires a passing, independently reviewed holdout.")
    put_json(
        directory / "retained.json",
        {
            "created_utc": datetime.now(UTC).isoformat(),
            "proposal": plan["proposal"],
            "candidate": plan["configs"][1],
            "source": plan["source"],
            "development": plan["development"],
            "holdout_report_sha256": digest(directory / "report.json"),
        },
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("prepare", "confirm"):
        command = commands.add_parser(name)
        command.add_argument("proposal", type=Path)
        command.add_argument("--out", type=Path, required=True)
        command.add_argument("--serving", required=True)
        command.add_argument("--pause-s", type=float, default=0)
        command.add_argument("--suite", type=Path)
        if name == "confirm":
            command.add_argument("--development", type=Path, required=True)
            command.add_argument("--holdout", type=Path, required=True)
    generation = commands.add_parser("generate")
    generation.add_argument("directory", type=Path)
    generation.add_argument("--resume", action="store_true")
    judge = commands.add_parser("judge")
    judge.add_argument("pairs", type=Path)
    judge.add_argument("config", type=Path)
    judge.add_argument("--out", type=Path, required=True)
    judge.add_argument("--serving", required=True)
    judge.add_argument(
        "--evidence", nargs="?", choices=("quotes", "passages", "bounded-passages"), const="quotes"
    )
    scoring = commands.add_parser("score")
    scoring.add_argument("directory", type=Path)
    scoring.add_argument("reviews", type=Path)
    scoring.add_argument("--human-panel")
    commands.add_parser("retain").add_argument("directory", type=Path)
    args = parser.parse_args()
    try:
        if args.command in {"prepare", "confirm"}:
            preregister(
                args.proposal,
                args.out,
                args.serving,
                getattr(args, "development", None),
                getattr(args, "holdout", None),
                args.pause_s,
                suite_path=args.suite,
            )
        elif args.command == "generate":
            asyncio.run(generate(args.directory, resume=args.resume))
        elif args.command == "judge":
            pairs = read_jsonl(args.pairs, TypeAdapter(Pair))
            config = load_toml(args.config, InstructionStage)
            if config.provider.revision is None:
                raise ValueError("Declare the judge checkpoint revision.")
            if args.evidence == "bounded-passages" and config.json_mode != "schema":
                raise ValueError("Bounded passage references require constrained JSON schema mode.")
            review_info = args.out.with_suffix(".reviewer.json")
            if review_info.exists():
                raise FileExistsError(review_info)
            pairs_sha = digest(args.pairs)
            asyncio.run(judge_pairs(pairs, config, args.out, evidence=args.evidence))
            put_json(
                review_info,
                {
                    **json.loads(reviewer_manifest(config, evidence=args.evidence)),
                    "serving": args.serving,
                    "pairs_sha256": pairs_sha,
                    "votes_sha256": digest(args.out),
                },
            )
        elif args.command == "score":
            score(args.directory, args.reviews, args.human_panel)
        else:
            retain(args.directory)
    except (ValueError, OSError, KeyError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
