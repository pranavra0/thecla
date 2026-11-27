"""Summarize matched trials and apply the preregistered promotion gates."""

from collections import defaultdict
from collections.abc import Sequence
from random import Random
from statistics import mean, median

from .benchmark import Case, Result, average
from .pairwise import SIDES, Pair, PairKey, Vote, validate_vote

DIMENSIONS = ("adherence", "fidelity", "factual")


def preference(winner: str, side: str) -> float:
    return 0.5 if winner == "tie" else float(winner == side)


def paired_value(baseline, candidate) -> dict[str, float | None]:
    return {
        "baseline": baseline,
        "candidate": candidate,
        "delta": candidate - baseline if baseline is not None and candidate is not None else None,
    }


def ratio(values: dict[str, float | None]) -> float | None:
    baseline, candidate = values["baseline"], values["candidate"]
    if baseline is None or candidate is None:
        return None
    if baseline == 0:
        return 1.0 if candidate == 0 else None
    return candidate / baseline


def confidence(by_task: dict[str, list[float]]) -> list[float]:
    """Stratified cluster bootstrap: resample cases within task, keeping seeds together."""
    random = Random(912)
    samples = sorted(
        mean(mean(random.choices(values, k=len(values))) for values in by_task.values())
        for _ in range(4000)
    )
    return [samples[100], samples[3899]]


def summarize(rows: Sequence[dict]) -> dict:
    summary = {
        "trials": len(rows),
        "cases": len({row["case"] for row in rows}),
        "compared": sum(row["preference"] is not None for row in rows),
        "candidate_preference": average(row["preference"] for row in rows),
        "order_disagreements": sum(row["disagreement"] for row in rows),
        "left_wins": sum(row["left_wins"] for row in rows),
        "right_wins": sum(row["right_wins"] for row in rows),
        "ties": sum(row["ties"] for row in rows),
    }
    for metric in (
        "success",
        "checks",
        "all_checks",
        *DIMENSIONS,
        "words",
        "total_ms",
        "first_text_ms",
        "input_tokens",
        "output_tokens",
        "total_tokens",
        "estimated_usd",
    ):
        available = [row[metric] for row in rows if None not in row[metric]]
        values = paired_value(
            average(pair[0] for pair in available),
            average(pair[1] for pair in available),
        )
        values["paired_trials"] = len(available)
        if metric in {"total_ms", "first_text_ms", "total_tokens", "estimated_usd"}:
            values["ratio"] = ratio(values)
        if metric in {"total_ms", "first_text_ms"} and available:
            values["baseline_median"] = median(pair[0] for pair in available)
            values["candidate_median"] = median(pair[1] for pair in available)
        summary[metric] = values
    return summary


def trial_measurements(
    case: Case,
    baseline: Result,
    candidate: Result,
    ordered: Sequence[tuple[PairKey, Vote]],
) -> dict:
    sides = [
        (vote.right, vote.left) if key.candidate_side == "left" else (vote.left, vote.right)
        for key, vote in ordered
    ]
    choices = [preference(vote.winner, key.candidate_side) for key, vote in ordered]
    same_text = baseline.text == candidate.text
    result = {
        "case": case.id,
        "task": case.task,
        "length": case.length_band,
        "genre": case.domain,
        "preference": (0.5 if same_text else average(choices)) if len(choices) == 2 else None,
        "disagreement": len(set(choices)) > 1,
        "left_wins": sum(vote.winner == "left" for _, vote in ordered),
        "right_wins": sum(vote.winner == "right" for _, vote in ordered),
        "ties": sum(vote.winner == "tie" for _, vote in ordered),
        "success": (baseline.error is None, candidate.error is None),
        "checks": tuple(average(row.checks.values()) for row in (baseline, candidate)),
        "all_checks": tuple(
            all(row.checks.values()) if row.checks else None for row in (baseline, candidate)
        ),
        "words": (baseline.words, candidate.words),
    }
    for dimension in DIMENSIONS:
        criteria = [item.id for item in case.criteria if item.dimension == dimension]
        result[dimension] = tuple(
            average(pair[index][criterion] for pair in sides for criterion in criteria)
            if len(sides) == 2
            else None
            for index in (0, 1)
        )
    for metric in ("total_ms", "first_text_ms", "estimated_usd", "input_tokens", "output_tokens"):
        result[metric] = tuple(
            getattr(row.metrics, metric) if row.metrics is not None else None
            for row in (baseline, candidate)
        )
    totals = []
    for row in (baseline, candidate):
        metric = row.metrics
        if metric is None or metric.input_tokens is None or metric.output_tokens is None:
            totals.append(None)
        else:
            totals.append(metric.input_tokens + metric.output_tokens)
    result["total_tokens"] = tuple(totals)
    return result


def score_experiment(
    cases: dict[str, Case],
    matches: Sequence[tuple[Result, Result]],
    pairs: Sequence[Pair],
    keys: Sequence[PairKey],
    votes: Sequence[Vote],
    *,
    minimum_quality_gain: float,
    max_latency_ratio: float,
    max_cost_ratio: float,
    require_confidence: bool,
) -> dict:
    expected = {pair.id: pair for pair in pairs}
    lookup = {key.id: key for key in keys}
    orientations = {
        (baseline.id, candidate.id, side): (cases[baseline.case_id], baseline.text, candidate.text)
        for baseline, candidate in matches
        if baseline.error is None and candidate.error is None
        for side in SIDES
    }
    if (
        len(expected) != len(pairs)
        or len(lookup) != len(keys)
        or expected.keys() != lookup.keys()
        or len(keys) != len(orientations)
        or {(key.baseline, key.candidate, key.candidate_side) for key in keys}
        != orientations.keys()
    ):
        raise ValueError("Pairs must contain both orientations for every successful draft match.")
    for key in keys:
        case, baseline_text, candidate_text = orientations[
            key.baseline, key.candidate, key.candidate_side
        ]
        pair = expected[key.id]
        contents = (
            (pair.left, pair.right) if key.candidate_side == "left" else (pair.right, pair.left)
        )
        if contents != (candidate_text, baseline_text) or (pair.prompt, pair.criteria) != (
            case.prompt,
            case.criteria,
        ):
            raise ValueError(f"{pair.id} does not match its benchmark prompt, rubric, or drafts.")
    received = {vote.id: vote for vote in votes}
    if len(received) != len(votes) or received.keys() - expected.keys():
        raise ValueError("Votes must be unique and reference a known pair.")
    ordered = defaultdict(list)
    for identifier, vote in received.items():
        validate_vote(expected[identifier], vote)
        key = lookup[identifier]
        ordered[(key.baseline, key.candidate)].append((key, vote))

    rows = [
        trial_measurements(
            cases[baseline.case_id], baseline, candidate, ordered[(baseline.id, candidate.id)]
        )
        for baseline, candidate in matches
    ]
    overall = summarize(rows)
    slices = {
        dimension: {
            value: summarize([row for row in rows if row[dimension] == value])
            for value in sorted({row[dimension] for row in rows})
        }
        for dimension in ("task", "length", "genre")
    }
    complete = overall["compared"] == len(rows)
    macro = interval = None
    if complete:
        by_task = {
            task: [
                mean(row["preference"] for row in rows if row["case"] == case.id)
                for case in cases.values()
                if case.task == task
            ]
            for task in slices["task"]
        }
        macro = mean(mean(values) for values in by_task.values())
        interval = confidence(by_task)
    blockers = []
    if not complete:
        blockers.append("Every match needs two successful drafts and both blinded votes.")
    if macro is not None and macro < 0.5 + minimum_quality_gain:
        blockers.append("Task-balanced prose preference misses the minimum gain.")
    if require_confidence and interval is not None and interval[0] <= 0.5:
        blockers.append("The case-clustered 95% interval includes no improvement.")
    for dimension in ("task", "length"):
        for value, summary in slices[dimension].items():
            if (
                summary["candidate_preference"] is not None
                and summary["candidate_preference"] < 0.5
            ):
                blockers.append(f"{dimension} {value}: prose preference regressed.")
            for metric in ("success", "checks", "all_checks", *DIMENSIONS):
                delta = summary[metric]["delta"]
                if delta is not None and delta < -1e-9:
                    blockers.append(f"{dimension} {value}: {metric} regressed.")
    for scope, summary in [
        ("overall", overall),
        *slices["task"].items(),
        *slices["length"].items(),
    ]:
        for metric in ("total_ms", "first_text_ms"):
            values = summary[metric]
            if values["paired_trials"] != summary["trials"] or values["ratio"] is None:
                blockers.append(f"{scope}: missing {metric} for a matched trial.")
            elif values["ratio"] > max_latency_ratio:
                blockers.append(f"{scope}: {metric} exceeded the latency budget.")
        metric = "estimated_usd" if summary["estimated_usd"]["paired_trials"] else "total_tokens"
        values = summary[metric]
        if values["paired_trials"] != summary["trials"] or values["ratio"] is None:
            blockers.append(f"{scope}: missing comparable cost or usage for a matched trial.")
        elif values["ratio"] > max_cost_ratio:
            blockers.append(f"{scope}: {metric} exceeded the cost or token budget.")
    return {
        "overall": overall,
        "slices": slices,
        "task_balanced_preference": macro,
        "case_clustered_95_percent_interval": interval,
        "expected_votes": len(pairs),
        "received_votes": len(votes),
        "passed": not blockers,
        "blockers": blockers,
    }
