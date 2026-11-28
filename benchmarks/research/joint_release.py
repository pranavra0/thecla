"""Join frozen prose decisions and Pangram document verdicts by exact output identity."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from random import Random
from typing import Annotated, Literal, TypeVar

from pydantic import Field, StringConstraints, TypeAdapter

from thecla.config import Settings
from thecla.document import Task

Hash = Annotated[str, StringConstraints(pattern=r"^[a-f0-9]{64}$")]
Genre = Literal["fiction", "nonfiction"]
DocumentLabel = Literal["Human", "Mixed", "AI"]
SegmentLabel = Literal["Human", "AI-Assisted", "AI-Generated"]


class Trial(Settings):
    id: str
    brief: str
    seed: int
    task: Task
    genre: Genre
    long: bool
    output_sha256: Hash | None
    eligible: bool


class Review(Settings):
    id: str
    output_sha256: Hash
    prose_fidelity_pass: bool


class Segment(Settings):
    label: SegmentLabel
    start_index: int = Field(ge=0)
    end_index: int = Field(ge=0)


class Scan(Settings):
    id: str
    input_sha256: Hash
    version: str
    prediction_short: DocumentLabel
    segments: tuple[Segment, ...]


T = TypeVar("T", Trial, Review, Scan)


def index(rows: list[T]) -> dict[str, T]:
    items = {row.id: row for row in rows}
    if len(items) != len(rows):
        raise ValueError("A trial ID appears more than once.")
    return items


def interval(brief_results: dict[str, list[bool]]) -> tuple[float, float] | None:
    clusters = [(sum(results), len(results)) for results in brief_results.values()]
    if len(clusters) < 2:
        return None
    rng = Random(22041)
    rates = []
    for _ in range(2_000):
        sample = rng.choices(clusters, k=len(clusters))
        rates.append(sum(passes for passes, _ in sample) / sum(size for _, size in sample))
    rates.sort()
    return rates[50], rates[1949]


def report(
    trials: list[Trial], reviews: list[Review], scans: list[Scan], version: str
) -> dict[str, object]:
    expected = index(trials)
    reviewed, scanned = index(reviews), index(scans)
    if (reviewed.keys() | scanned.keys()) - expected.keys():
        raise ValueError("There are review or scan IDs outside the frozen trial manifest.")
    groups: dict[str, Counter[str]] = {
        "overall": Counter(),
        "fiction": Counter(),
        "nonfiction": Counter(),
        "long": Counter(),
    }
    outcomes: dict[str, dict[str, list[bool]]] = defaultdict(lambda: defaultdict(list))
    for trial in trials:
        review = reviewed.get(trial.id)
        scan = scanned.get(trial.id)
        if review is not None and review.output_sha256 != trial.output_sha256:
            raise ValueError(f"The prose review for {trial.id} used a different draft.")
        if scan is not None and (
            scan.input_sha256 != trial.output_sha256
            or scan.version != version
            or not trial.eligible
        ):
            raise ValueError(f"The Pangram result for {trial.id} does not match the protocol.")
        if scan is not None and any(s.end_index <= s.start_index for s in scan.segments):
            raise ValueError(f"The Pangram result for {trial.id} has an invalid segment.")

        keys = ["overall", trial.genre, trial.task]
        if trial.long:
            keys.append("long")
        for key in keys:
            counts = groups.setdefault(key, Counter())
            counts["trials"] += 1
            counts["eligible"] += trial.eligible
            counts["reviewed"] += review is not None
            passed = review is not None and review.prose_fidelity_pass
            counts["prose_fidelity"] += passed
            joint = passed and scan is not None and scan.prediction_short == "Human"
            outcomes[key][trial.brief].append(joint)
            counts["joint"] += joint
            if scan is None:
                counts["unscanned"] += 1
                continue
            counts[scan.prediction_short] += 1
            counts.update(f"segment:{segment.label}" for segment in scan.segments)

    total = groups["overall"]
    trials_by_brief: dict[str, set[int]] = {}
    for trial in trials:
        seeds = trials_by_brief.setdefault(trial.brief, set())
        if trial.seed in seeds:
            raise ValueError(f"Duplicate seed {trial.seed} for brief {trial.brief}.")
        seeds.add(trial.seed)
    coverage = (
        len(trials_by_brief) >= 24
        and all(len(seeds) >= 2 for seeds in trials_by_brief.values())
        and len({trial.brief for trial in trials if trial.long}) >= 8
        and all(
            len({trial.brief for trial in trials if trial.task == task}) >= 4
            for task in ("compose", "continue", "rewrite", "naturalize", "copyedit", "adapt")
        )
    )
    meets_rates = (
        total["trials"] > 0
        and total["prose_fidelity"] / total["trials"] >= 0.70
        and total["joint"] / total["trials"] >= 0.60
        and all(
            groups[key]["trials"] > 0 and groups[key]["joint"] / groups[key]["trials"] >= 0.50
            for key in ("fiction", "nonfiction", "long")
        )
    )
    return {
        "pangram_version": version,
        "manifest_meets_coverage": coverage,
        "meets_joint_rate_requirements": meets_rates,
        "groups": {
            name: {
                **value,
                "joint_rate": value["joint"] / value["trials"] if value["trials"] else None,
                "joint_clustered_95_percent_interval": interval(outcomes[name]),
            }
            for name, value in groups.items()
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trials", type=Path)
    parser.add_argument("reviews", type=Path)
    parser.add_argument("scans", type=Path)
    parser.add_argument("--version", default="4.1")
    args = parser.parse_args()
    trials = TypeAdapter(list[Trial]).validate_json(args.trials.read_bytes())
    reviews = TypeAdapter(list[Review]).validate_json(args.reviews.read_bytes())
    scans = TypeAdapter(list[Scan]).validate_json(args.scans.read_bytes())
    print(json.dumps(report(trials, reviews, scans, args.version), indent=2))


if __name__ == "__main__":
    main()
