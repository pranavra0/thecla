import json

import pytest

from evaluation.detectors import evaluate, load_jsonl, score_metrics


def sample():
    return [
        {
            "id": "h1",
            "authorship": "human",
            "genre": "essay",
            "length_band": "short",
            "detector_scores": {"d": 0.1},
        },
        {
            "id": "a1",
            "authorship": "ai_generated",
            "genre": "essay",
            "length_band": "short",
            "detector_scores": {"d": 0.9},
        },
        {
            "id": "mix",
            "authorship": "ai_assisted",
            "genre": "email",
            "length_band": "long",
            "detector_scores": {"d": 0.5},
        },
    ]


def test_binary_metrics_exclude_mixed_authorship():
    result = score_metrics(sample(), "d")
    assert result["n"] == 2
    assert result["excluded_or_missing"] == 1
    assert result["auroc"] == 1
    assert result["false_positive_rate"] == 0
    assert result["confusion"] == {"tp": 1, "fp": 0, "tn": 1, "fn": 0}


def test_explicit_binary_label_can_score_assisted_text():
    rows = [{"binary_label": 1, "detector_scores": {"d": 0.8}}]
    assert score_metrics(rows, "d")["n"] == 1


def test_stratifies_and_serializes(tmp_path):
    path = tmp_path / "scores.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in sample()), encoding="utf-8")
    report = evaluate(load_jsonl(path))
    assert report["strata"]["genre"]["email"]["d"]["n"] == 0
    assert report["metadata"]["records"] == 3


def test_rejects_invalid_probabilities():
    with pytest.raises(ValueError, match="probabilities"):
        score_metrics([{"authorship": "human", "detector_scores": {"d": 1.2}}], "d")


def test_auc_handles_ties():
    rows = [
        {"authorship": "human", "detector_scores": {"d": 0.5}},
        {"authorship": "ai", "detector_scores": {"d": 0.5}},
    ]
    assert score_metrics(rows, "d")["auroc"] == 0.5
