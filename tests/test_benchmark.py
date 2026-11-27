from thecla.benchmark import Prediction, Result, Review, report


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
