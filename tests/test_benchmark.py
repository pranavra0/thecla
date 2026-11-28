import asyncio
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from pathlib import Path

import pytest

from thecla import benchmark
from thecla.benchmark import Case, DetectorProtocol, Prediction, Result, Review, check_case, report
from thecla.config import PipelineConfig
from thecla.inference import CompletionDelta, CompletionRequest, Usage
from thecla.pipeline import Pipeline, build_pipeline
from thecla.stages import Assessment, Criterion, Judgment, validate_assessment


def test_audit_uses_provenance_and_version() -> None:
    rows = [
        Result(id="a", case_id="1", group="rolling", domain="fiction"),
        Result(id="b", case_id="1", group="rolling", domain="fiction"),
        Result(id="c", case_id="1", group="control", domain="fiction", authorship="human"),
    ]
    predictions = [
        Prediction(id="a", detector="Example", version="1", flagged=False),
        Prediction(id="a", detector="Example", version="2", flagged=True),
        Prediction(id="c", detector="Example", version="1", flagged=True),
    ]
    summary = report(rows, [Review(id="a", quality=4, adherence=2)], predictions)
    assert summary.variants["rolling"].quality_1_to_5 == 4
    cohorts = summary.detector_audit
    assert [(row.metric, row.error_rate, row.eligible) for row in cohorts] == [
        ("false_positive_rate", 1.0, 1),
        ("false_negative_rate", 1.0, 2),
        ("false_negative_rate", 0.0, 2),
    ]


def test_resume_preserves_finished_trials_and_retries_a_partial_write(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = 0

    async def generate(_request: CompletionRequest) -> AsyncGenerator[CompletionDelta, None]:
        nonlocal calls
        calls += 1
        yield CompletionDelta(text="The draft.")
        yield CompletionDelta(finish="stop", usage=Usage(12, 4))

    @asynccontextmanager
    async def open_pipeline(config: PipelineConfig) -> AsyncGenerator[Pipeline, None]:
        yield build_pipeline(config, generate)

    async def stop_after_first() -> None:
        if calls:
            raise RuntimeError("interrupted")

    monkeypatch.setattr(benchmark, "open_pipeline", open_pipeline)
    config = PipelineConfig()
    case = Case(id="letter", domain="correspondence", prompt="Write a letter.")
    dataset = benchmark.Dataset(cases=(case, case.model_copy(update={"id": "memo"})))
    out = tmp_path / "run"
    with pytest.raises(RuntimeError, match="interrupted"):
        asyncio.run(benchmark.run(dataset, [config], [41], out, before_trial=stop_after_first))
    path = out / "results.jsonl"
    first = path.read_bytes()
    with path.open("ab") as file:
        file.write(b'{"id":')

    for _ in range(2):
        asyncio.run(benchmark.run(dataset, [config], [41], out, resume=True))
    assert calls == 2
    assert path.read_bytes().startswith(first)
    assert len(path.read_bytes().splitlines()) == 2


def test_detector_keeps_eligible_abstentions_and_excludes_short_documents() -> None:
    results = [
        Result(
            id="human", case_id="1", group="control", domain="memo", authorship="human", words=80
        ),
        Result(id="long", case_id="1", group="template", domain="memo", words=100),
        Result(id="short", case_id="1", group="template", domain="memo", words=20),
    ]
    protocol = DetectorProtocol(detector="example", version="1", min_words=50, rule="Fixed cutoff")
    predictions = [Prediction(id="long", detector="example", version="1", flagged=None)]
    summary = report(results, [], predictions, [protocol])
    assert [(row.eligible, row.tested, row.error_rate) for row in summary.detector_audit] == [
        (1, 0, None),
        (1, 0, None),
    ]


def test_case_checks_require_heading_lines_and_exact_phrase_count() -> None:
    case = Case(
        id="memo",
        domain="policy",
        prompt="Write the memo.",
        headings=["Evidence", "Implementation"],
        exact_counts={"the plan": 1},
    )
    draft = "## Evidence\n\nThe plan is ready. The planner called.\n\n**Implementation**\n"
    assert all(check_case(case, draft, len(draft.split())).values())
    wrong = check_case(case, draft + "\n## Evidence\n\nUpdate the plan.", 20)
    assert not any(wrong.values())


def test_semantic_assessment_rejects_invented_evidence() -> None:
    criteria = (Criterion(id="cost", instruction="Preserve the $350 cost.", dimension="factual"),)
    assessment = Assessment(
        quality=2,
        judgments=(Judgment(id="cost", passed=True, evidence="$350", reason="Correct cost."),),
    )
    assert validate_assessment(assessment, criteria, "A separate item costs $350.") == assessment
    with pytest.raises(ValueError, match="quoted from the draft"):
        validate_assessment(assessment, criteria, "A separate item costs $35.")


def test_detector_binds_its_classification_to_text_and_reports_mixed_flag_rate() -> None:
    from hashlib import sha256

    document = Result(
        id="mixed",
        case_id="1",
        domain="memo",
        group="control",
        authorship="mixed",
        text="A human draft with recorded model edits.",
        words=8,
        source="Recorded human first draft and model edit.",
    )
    prediction = Prediction(
        id="mixed",
        detector="example",
        version="1+document-v1",
        flagged=True,
        text_sha256=sha256(document.text.encode()).hexdigest(),
    )
    result = report([document], [], [prediction]).detector_audit[0]
    assert result.metric == "flag_rate"
    assert result.error_rate == 1
    with pytest.raises(ValueError, match="different document text"):
        report([document.model_copy(update={"text": "Replacement text"})], [], [prediction])
