from __future__ import annotations

from pathlib import Path

import pytest

from evaluation.ifeval import export, prepare
from evaluation.review import blind_pairs
from evaluation.run import _key, check_task, load_tasks, write_report


def test_corpus_has_diverse_unique_task_ids_and_checks() -> None:
    tasks = load_tasks()
    assert len(tasks) >= 10
    assert len({task["id"] for task in tasks}) == len(tasks)
    assert {"creative", "technical", "source-grounded", "professional"} <= {
        task["genre"] for task in tasks
    }
    assert all(task.get("checks") for task in tasks)


def test_literal_checks_enforce_requested_format_and_terms() -> None:
    result = check_task(
        "1. Water the soil.\n2. Check drainage.",
        {
            "numbered_items": 2,
            "sentences": 2,
            "required_terms": ["soil"],
            "forbidden_terms": ["flood"],
        },
    )
    assert result == {
        "passed": 4,
        "total": 4,
        "checks": {
            "required:soil": True,
            "forbidden:flood": True,
            "exact:sentences": True,
            "exact:numbered_items": True,
        },
    }


def test_run_key_changes_for_strategy_and_seed() -> None:
    task = {"id": "x", "brief": "Write."}
    assert _key(task, "legacy", {"seed": 1}) != _key(task, "paper", {"seed": 1})
    assert _key(task, "legacy", {"seed": 1}) != _key(task, "legacy", {"seed": 2})


def test_report_marks_unpaired_and_failed_runs(tmp_path: Path) -> None:
    rows = [
        {
            "task_id": "a",
            "strategy": "legacy",
            "status": "complete",
            "deterministic": {"passed": 2, "total": 3},
        },
        {"task_id": "a", "strategy": "paper", "status": "failed", "error": "timeout"},
    ]
    report = tmp_path / "report.md"
    write_report(rows, report)
    text = report.read_text()
    assert "incomplete" in text
    assert "legacy checks" in text
    assert "timeout" in text


def test_ifeval_preserves_exact_prompt_and_rejects_an_incomplete_export() -> None:
    row = {"key": 7, "prompt": "No commas.\n", "instruction_id_list": ["punctuation:no_comma"]}
    tasks = prepare([row], limit=1, seed=1)
    with pytest.raises(ValueError, match="exactly one completed run"):
        export(tasks, [], "registry")
    inputs, responses = export(
        tasks,
        [{
            "strategy": "registry", "task_id": "ifeval-7", "run_key": "one",
            "status": "complete", "text": "A sentence.",
        }],
        "registry",
    )
    assert inputs == [row]
    assert responses == [{"prompt": "No commas.\n", "response": "A sentence."}]


def test_blind_pairs_hide_identity_and_require_matching_configuration() -> None:
    task = {"id": "one", "brief": "Write a draft."}
    rows = [
        {
            "task_id": "one", "strategy": strategy, "run_key": str(index),
            "config": config, "status": "complete", "text": draft,
        }
        for index, (strategy, config, draft) in enumerate([
            ("registry", {"seed": 1}, "Draft one."),
            ("legacy", {"seed": 1}, "Draft two."),
            ("base", {"seed": 2}, "Draft three."),
        ])
    ]
    pairs, key = blind_pairs(rows, [task], seed=41271)
    assert len(pairs) == 1
    pair = pairs[0]
    assert set(pair) == {"id", "brief", "source", "a", "b"}
    assert {key[pair["id"]]["a"], key[pair["id"]]["b"]} == {"registry", "legacy"}
