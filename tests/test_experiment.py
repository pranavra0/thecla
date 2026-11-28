import json
from pathlib import Path

import pytest

from thecla.benchmark import Case, Result
from thecla.experiment import artifacts, verify
from thecla.pairwise import (
    CriterionEvidence,
    EvidenceVerdict,
    Pair,
    Vote,
    bind_evidence,
    make_pairs,
    numbered_passages,
    resolve_passages,
    review_schema,
)
from thecla.pipeline import Metrics
from thecla.research_report import score_experiment
from thecla.stages import Criterion


def test_pairwise_evidence_must_come_from_the_assigned_draft_and_brief() -> None:
    pair = Pair(
        id="pair",
        prompt="The pickup starts at nine.",
        left="Pickup starts at\n nine.",
        right="See you at the pickup.",
        criteria=(Criterion(id="time", dimension="factual", instruction="Give the pickup time."),),
    )
    found = CriterionEvidence(
        excerpt="starts at nine",
        reference="starts at nine",
        reason="Preserves the start time.",
        passed=True,
    )
    missing = CriterionEvidence(
        excerpt=None,
        reference="starts at nine",
        reason="Omits the start time.",
        passed=False,
    )
    review = EvidenceVerdict(
        left={"time": found}, right={"time": missing}, winner="left", reason="States the time."
    )
    assert bind_evidence(pair, review).right == {"time": False}
    with pytest.raises(ValueError, match="absent from the draft"):
        bind_evidence(pair, review.model_copy(update={"right": {"time": found}}))
    with pytest.raises(ValueError, match="absent from the brief"):
        bad_reference = found.model_copy(update={"reference": "starts at ten"})
        bind_evidence(pair, review.model_copy(update={"left": {"time": bad_reference}}))
    with pytest.raises(ValueError, match="passed without draft evidence"):
        unsupported = missing.model_copy(update={"passed": True})
        bind_evidence(pair, review.model_copy(update={"right": {"time": unsupported}}))
    refs = {"prompt": numbered_passages(pair.prompt), "left": {"1": pair.left}, "right": {}}
    indexed = review.model_copy(
        update={
            "left": {"time": found.model_copy(update={"excerpt": "1", "reference": "1"})},
            "right": {"time": missing.model_copy(update={"reference": "1"})},
        }
    )
    assert bind_evidence(pair, resolve_passages(indexed, refs)).left == {"time": True}
    with pytest.raises(ValueError, match="missing passage"):
        resolve_passages(indexed, {"prompt": {}, "left": refs["left"], "right": {}})
    schema: dict = review_schema(pair, "bounded-passages", refs)
    properties = schema["properties"]["left"]["properties"]["time"]["properties"]
    assert properties["excerpt"]["enum"] == [None, "1"]
    assert properties["reference"]["enum"] == ["1"]


def test_blind_reviews_keep_order_effects_and_task_regressions() -> None:
    cases = {
        task: Case(
            id=task,
            domain="fiction",
            task=task,
            length_band="short",
            prompt=f"Task: {task}",
            criteria=(
                Criterion(id="fact", instruction="Preserve the date.", dimension="fidelity"),
            ),
        )
        for task in ("original", "rewrite")
    }
    metrics = Metrics(
        calls=1,
        input_tokens=12,
        output_tokens=20,
        first_text_ms=1,
        generation_ms=6,
        total_ms=7,
        estimated_usd=None,
        finish="stop",
    )

    def draft(case: Case, profile: str) -> Result:
        return Result(
            id=f"{case.id}-{profile}",
            case_id=case.id,
            group=profile,
            domain=case.domain,
            text=f"{profile} draft",
            checks={"constraint": True},
            metrics=metrics,
        )

    matches = [(draft(case, "baseline"), draft(case, "candidate")) for case in cases.values()]
    pairs, keys = make_pairs(cases, matches)
    assert len(pairs) == 4
    for pair in pairs:
        assert set(pair.model_dump()) == {"id", "prompt", "left", "right", "criteria"}
    votes = [
        Vote(
            id=key.id,
            winner=key.candidate_side if key.baseline.startswith("original") else "left",
            reason="The preferred draft is clearer.",
            left={"fact": key.candidate_side == "right" or key.baseline.startswith("original")},
            right={"fact": key.candidate_side == "left" or key.baseline.startswith("original")},
        )
        for key in keys
    ]

    def score(rows: list[Vote]):
        return score_experiment(
            cases,
            matches,
            pairs,
            keys,
            rows,
            minimum_quality_gain=0.05,
            max_latency_ratio=1.35,
            max_cost_ratio=1.25,
            require_confidence=False,
        )

    assessment = score(votes)
    assert assessment["task_balanced_preference"] == 0.75
    assert assessment["overall"]["order_disagreements"] == 1
    assert assessment["overall"]["estimated_usd"]["paired_trials"] == 0
    assert assessment["blockers"] == [
        "task rewrite: fidelity regressed.",
        "length short: fidelity regressed.",
    ]
    assert not score(votes[:-1])["passed"]
    with pytest.raises(ValueError, match="unique"):
        score(votes + votes[:1])


def test_artifact_verification_detects_posthoc_changes(tmp_path: Path) -> None:
    path = tmp_path / "dataset.json"
    path.write_text(json.dumps({"cases": ["write a brief"]}))
    expected = artifacts(tmp_path, ("dataset.json",))
    verify(tmp_path, expected)
    path.write_text(json.dumps({"cases": ["substitute an easier brief"]}))
    with pytest.raises(ValueError, match="Artifacts changed"):
        verify(tmp_path, expected)


def test_retention_requires_a_verified_holdout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import asyncio

    from pydantic import TypeAdapter

    from thecla import experiment
    from thecla.benchmark import Dataset, check_case, read_jsonl, write_jsonl
    from thecla.config import PipelineConfig
    from thecla.pairwise import Pair, PairKey

    development = tmp_path / "development.json"
    holdout = tmp_path / "holdout.json"
    for path in (development, holdout):
        cases = [
            {
                "id": f"{path.stem}-{task}-{index}",
                "domain": task,
                "task": task,
                "prompt": f"{path.stem} writing task {task} {index}",
                "length_band": band,
                "min_words": 1,
                "max_words": 4,
                "criteria": [{"id": "form", "instruction": "Follow the writing task."}],
            }
            for task in sorted(experiment.TASKS)
            for index, band in enumerate(("short", "long"))
        ]
        experiment.put_json(path, {"cases": cases})
    suite = tmp_path / "suite.toml"
    suite.write_text(
        'version = "test"\n'
        'development_dataset = "development.json"\n'
        f'development_sha256 = "{experiment.digest(development)}"\n'
        f'holdout_sha256 = "{experiment.digest(holdout)}"\n'
        "development_seeds = [1]\nholdout_seeds = [2, 3]\nminimum_cases_per_task = 2\n"
        "minimum_quality_gain = 0.05\nmax_latency_ratio = 1.35\nmax_cost_ratio = 1.25\n"
    )
    monkeypatch.setattr(experiment, "SUITE", suite)
    baseline, candidate = tmp_path / "baseline.toml", tmp_path / "candidate.toml"
    for config in (baseline, candidate):
        config.write_text(f'name = "{config.stem}"\n[provider]\nrevision = "test"\n')
    proposal = tmp_path / "proposal.toml"
    proposal.write_text(
        'title = "Test candidate"\nhypothesis = "The candidate meets the promotion rules."\n'
        f'baseline = "{baseline}"\ncandidate = "{candidate}"\n'
    )
    metrics = Metrics(
        calls=1,
        input_tokens=10,
        output_tokens=5,
        first_text_ms=1,
        generation_ms=2,
        total_ms=2,
        estimated_usd=None,
        finish="stop",
    )

    async def simulate(
        dataset: Dataset,
        configs: list[PipelineConfig],
        seeds: list[int],
        directory: Path,
        *,
        include_criteria: bool,
        pause_s: float,
        resume: bool = False,
    ) -> None:
        assert not include_criteria and pause_s == 0 and not resume
        directory.mkdir()
        experiment.put_json(directory / "manifest.json", {"seeds": seeds})
        write_jsonl(
            directory / "results.jsonl",
            [
                Result(
                    id=f"{case.id}-{seed}-{profile.name}",
                    case_id=case.id,
                    domain=case.domain,
                    seed=seed,
                    group=profile.name,
                    text=f"{profile.name} text",
                    words=2,
                    metrics=metrics,
                    checks=check_case(case, f"{profile.name} text", 2),
                )
                for case in dataset.cases
                for seed in seeds
                for profile in configs
            ],
        )

    monkeypatch.setattr(experiment, "run", simulate)

    def review(directory: Path) -> None:
        blind = read_jsonl(directory / "pairs.jsonl", TypeAdapter(Pair))
        keys = read_jsonl(directory / "pair-key.jsonl", TypeAdapter(PairKey))
        assert len(blind) == len(keys)
        assessments = directory / "test-reviews.jsonl"
        write_jsonl(
            assessments,
            [
                Vote(
                    id=key.id,
                    winner=key.candidate_side,
                    reason="Test verdict.",
                    left={"form": True},
                    right={"form": True},
                )
                for key in keys
            ],
        )
        experiment.score(directory, assessments, "Synthetic test panel")

    dev_run = tmp_path / "dev-run"
    experiment.preregister(proposal, dev_run, "local fixture", None, None, 0)
    asyncio.run(experiment.generate(dev_run))
    review(dev_run)
    with pytest.raises(ValueError, match="Retention requires"):
        experiment.retain(dev_run)

    private_run = tmp_path / "private-run"
    experiment.preregister(proposal, private_run, "local fixture", dev_run, holdout, 0)
    asyncio.run(experiment.generate(private_run))
    review(private_run)
    experiment.retain(private_run)
    assert experiment.get_json(private_run / "retained.json")["candidate"]["name"] == "candidate"

    report_path = private_run / "report.json"
    forged = experiment.get_json(report_path)
    forged["task_balanced_preference"] = 0.99
    report_path.write_text(json.dumps(forged))
    with pytest.raises(ValueError, match="differs"):
        experiment.retain(private_run)
