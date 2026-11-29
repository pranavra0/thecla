"""Offline evaluation of recorded AI-text detector scores.

Input is JSONL with one object per document: id, text, authorship, genre,
length_band and detector_scores (mapping detector name to AI probability).
No network clients are implemented here; scores must be supplied explicitly.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

HUMAN_LABELS = {"human", "human_authored"}
AI_LABELS = {"ai", "ai_generated", "model_generated", "halo_generated"}


def load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    records = []
    with Path(path).open(encoding="utf-8") as stream:
        for line_no, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON on line {line_no}: {exc}") from exc
            if not isinstance(row, dict):
                raise ValueError(f"Line {line_no} must be a JSON object")
            records.append(row)
    return records


def _target(row: dict[str, Any]) -> int | None:
    """Only unambiguously human-only and AI-only documents enter binary scores."""
    if row.get("binary_label") in (0, 1, False, True):
        return int(row["binary_label"])
    label = str(row.get("authorship", "")).lower()
    if label in HUMAN_LABELS:
        return 0
    if label in AI_LABELS:
        return 1
    # Mixed/assisted provenance is deliberately not coerced into either class.
    return None


def _auc(pairs: list[tuple[float, int]]) -> float | None:
    positives = sum(y for _, y in pairs)
    negatives = len(pairs) - positives
    if not positives or not negatives:
        return None
    ordered = sorted(pairs)
    rank_sum = 0.0
    i = 0
    while i < len(ordered):
        j = i + 1
        while j < len(ordered) and ordered[j][0] == ordered[i][0]:
            j += 1
        average_rank = ((i + 1) + j) / 2
        rank_sum += average_rank * sum(y for _, y in ordered[i:j])
        i = j
    return (rank_sum - positives * (positives + 1) / 2) / (positives * negatives)


def score_metrics(
    rows: list[dict[str, Any]], detector: str, threshold: float = 0.5
) -> dict[str, Any]:
    if not 0 <= threshold <= 1:
        raise ValueError("Threshold must be in [0, 1]")
    pairs = []
    missing = excluded = 0
    reported_scores: list[float] = []
    for row in rows:
        label = _target(row)
        score = row.get("detector_scores", {}).get(detector)
        if label is None:
            excluded += 1
        if score is None and label is not None:
            missing += 1
        if score is None:
            continue
        try:
            score = float(score)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"Non-numeric {detector!r} score for {row.get('id', '<unknown>')}"
            ) from exc
        if not math.isfinite(score) or not 0 <= score <= 1:
            raise ValueError(f"{detector!r} scores must be finite probabilities in [0, 1]")
        reported_scores.append(score)
        if label is not None:
            pairs.append((score, label))
    tp = fp = tn = fn = 0
    brier = 0.0
    for score, y in pairs:
        pred = score >= threshold
        tp += pred and y == 1
        fp += pred and y == 0
        tn += not pred and y == 0
        fn += not pred and y == 1
        brier += (score - y) ** 2

    def div(n: float, d: int) -> float | None:
        return n / d if d else None

    return {
        "n": len(pairs),
        "excluded_or_missing": missing + excluded,
        "missing_labeled_scores": missing,
        "no_binary_label": excluded,
        "reported_scores": len(reported_scores),
        "mean_reported_score": div(sum(reported_scores), len(reported_scores)),
        "threshold": threshold,
        "auroc": _auc(pairs),
        "accuracy": div(tp + tn, len(pairs)),
        "precision": div(tp, tp + fp),
        "recall": div(tp, tp + fn),
        "false_positive_rate": div(fp, fp + tn),
        "false_negative_rate": div(fn, fn + tp),
        "brier_score": div(brier, len(pairs)),
        "confusion": {"tp": tp, "fp": fp, "tn": tn, "fn": fn},
    }


def evaluate(rows: list[dict[str, Any]], threshold: float = 0.5) -> dict[str, Any]:
    if not 0 <= threshold <= 1:
        raise ValueError("Threshold must be in [0, 1]")
    detectors = sorted({name for row in rows for name in row.get("detector_scores", {})})
    output: dict[str, Any] = {"overall": {}, "strata": {}}
    for name in detectors:
        output["overall"][name] = score_metrics(rows, name, threshold)
    for field in (
        "authorship", "genre", "length_band", "language_background", "generator", "transformation",
    ):
        groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in rows:
            groups[str(row.get(field, "unspecified"))].append(row)
        output["strata"][field] = {
            group: {name: score_metrics(group_rows, name, threshold) for name in detectors}
            for group, group_rows in sorted(groups.items())
        }
    output["metadata"] = {
        "records": len(rows),
        "threshold": threshold,
        "binary_label_policy": (
            "human and AI-only labels; mixed/assisted excluded unless "
            "binary_label is explicitly supplied"
        ),
    }
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", help="JSONL recorded scores")
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--output", help="write JSON report (default: stdout)")
    args = parser.parse_args()
    report = json.dumps(evaluate(load_jsonl(args.input), args.threshold), indent=2, sort_keys=True)
    if args.output:
        Path(args.output).write_text(report + "\n", encoding="utf-8")
    else:
        print(report)


if __name__ == "__main__":
    main()
