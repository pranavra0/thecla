"""Run Qwen3-14B-Base on Colab and pair it with the archived Qwen3-8B baseline."""

import argparse
import asyncio
import json
import sys
from hashlib import sha256
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from thecla.benchmark import Dataset, Result, make_pairs, run, write_jsonl  # noqa: E402
from thecla.config import load_config  # noqa: E402


def digest(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


async def generate(args: argparse.Namespace) -> None:
    dataset_path = ROOT / "benchmarks/research/development-v1.json"
    baseline_path = ROOT / "baseline/qwen3-8b-baseline.json"
    candidate_path = ROOT / "configs/research/remote/qwen3-14b-base-colab.toml"
    dataset = Dataset.model_validate_json(dataset_path.read_bytes())
    reference = json.loads(baseline_path.read_text("utf-8"))
    plan = reference["baseline_profile"]
    expected = {case.id for case in dataset.cases}
    baseline_rows = [Result.model_validate(row) for row in reference["results"]]
    if (
        reference["format"] != "thecla-colab-baseline-v1"
        or reference["dataset_sha256"] != digest(dataset_path)
        or {(row.case_id, row.seed) for row in baseline_rows} != {(case_id, 41) for case_id in expected}
        or any(row.error or row.authorship != "ai" for row in baseline_rows)
    ):
        raise ValueError("The archived baseline does not match this frozen development dataset.")

    candidate_config = load_config(candidate_path)
    if (
        candidate_config.provider.model != "Qwen/Qwen3-14B-Base"
        or candidate_config.provider.revision != "0b0bd3732e2c374d483664439ea334928b65f304"
        or candidate_config.sampling.max_tokens != 2300
        or candidate_config.sampling.temperature != 0.8
        or candidate_config.sampling.top_p != 0.95
    ):
        raise ValueError("The candidate profile differs from the prepared Colab screen.")

    candidate_dir = args.out / "candidate-generation"
    await run(dataset, [candidate_config], [41], candidate_dir, include_criteria=False, pause_s=2)
    candidate_rows = [
        Result.model_validate_json(line)
        for line in (candidate_dir / "results.jsonl").read_text("utf-8").splitlines()
        if line.strip()
    ]
    if (
        {(row.case_id, row.seed) for row in candidate_rows} != {(case_id, 41) for case_id in expected}
        or any(row.error or row.authorship != "ai" for row in candidate_rows)
    ):
        raise ValueError("The candidate generation is incomplete; inspect candidate-generation/results.jsonl.")

    cases = {case.id: case for case in dataset.cases}
    baseline_by_case = {row.case_id: row for row in baseline_rows}
    candidate_by_case = {row.case_id: row for row in candidate_rows}
    matched = [(baseline_by_case[case.id], candidate_by_case[case.id]) for case in dataset.cases]
    pairs, pair_key = make_pairs(cases, matched)
    write_jsonl(args.out / "pairs.jsonl", pairs)
    write_jsonl(args.out / "pair-key.jsonl", pair_key)
    write_jsonl(args.out / "results.jsonl", [*baseline_rows, *candidate_rows])

    manifest = {
        "kind": "matched-development-screen-with-replayed-baseline",
        "dataset_sha256": digest(dataset_path),
        "baseline": {
            "plan_sha256": reference["baseline_plan_sha256"],
            "profile": plan,
            "serving": reference["serving"],
            "results_sha256": digest(baseline_path),
        },
        "candidate": candidate_config.model_dump(mode="json"),
        "candidate_config_sha256": digest(candidate_path),
        "candidate_results_sha256": digest(candidate_dir / "results.jsonl"),
        "baseline_case_ids": sorted(expected),
        "seed": 41,
        "candidate_serving": args.serving,
        "candidate_startup_seconds": args.startup_seconds,
        "limitations": [
            "The baseline is replayed from the prior local Qwen3-8B run.",
            "Quantization and hardware differ: baseline Q4_K_M on RTX 3070 Ti; candidate bitsandbytes 4-bit on Colab.",
            "This is a development screen; blind pairs require human review and no holdout decision is made.",
        ],
    }
    (args.out / "screen.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--serving", required=True)
    parser.add_argument("--startup-seconds", type=float, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    asyncio.run(generate(args))


if __name__ == "__main__":
    main()
