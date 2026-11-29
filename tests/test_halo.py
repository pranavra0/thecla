from __future__ import annotations

import json

import pytest

from thecla.halo import CopySegment, FrontierSegment, RunRequest, _copy_counts, run


class FakeBase:
    def __init__(self, responses: list[list[str]]) -> None:
        self.responses = iter(responses)
        self.calls: list[tuple[str, int, float, int]] = []

    async def sample(
        self, prompt: str, *, n: int, temperature: float, max_tokens: int
    ) -> list[str]:
        self.calls.append((prompt, n, temperature, max_tokens))
        return next(self.responses)


class FakeFrontier:
    def __init__(self, decisions: list[dict[str, object]]) -> None:
        self.decisions = iter(decisions)
        self.prompts: list[str] = []
        self.schemas: list[dict[str, object]] = []

    async def decide(self, prompt: str, output_schema: dict[str, object]) -> str:
        self.prompts.append(prompt)
        self.schemas.append(output_schema)
        decision = next(self.decisions)
        for key in ("prompt", "n", "temperature", "max_tokens", "draft"):
            decision.setdefault(key, None)
        return json.dumps(decision)


@pytest.mark.asyncio
async def test_multiround_sample_copy_check_and_submit() -> None:
    base = FakeBase([["The rain started.", "A quiet street."]])
    frontier = FakeFrontier(
        [
            {"action": "sample", "prompt": "A rainy scene"},
            {
                "action": "check_copy_rate",
                "draft": "<copy user=0 c0=0 c1=5/> <copy gen=0 c0=0 c1=16/>",
            },
            {
                "action": "submit",
                "draft": "<copy user=1 c0=0 c1=13/> <copy gen=1 c0=0 c1=15/>",
            },
        ]
    )

    events = [
        event.model_dump(mode="json")
        async for event in run(
            RunRequest(brief="Write a scene", context="extra context"), base, frontier
        )
    ]

    assert [event["type"] for event in events] == [
        "sampling",
        "samples",
        "checked",
        "result",
    ]
    assert base.calls == [("A rainy scene", 4, 1.05, 150)]
    assert events[1]["samples"] == [
        {"id": 0, "text": "The rain started."},
        {"id": 1, "text": "A quiet street."},
    ]
    assert events[-1]["text"] == "extra context A quiet street."
    assert events[-1]["segments"][0] == {
        "kind": "user",
        "text": "extra context",
        "source_id": 1,
        "start": 0,
        "end": 13,
    }
    # Each stateless decision sees the stable source IDs and full text after sampling.
    assert "GEN SOURCE 0" in frontier.prompts[1]
    assert "GEN SOURCE 1" in frontier.prompts[2]
    assert "Expanded candidate:" in frontier.prompts[2]


@pytest.mark.asyncio
async def test_unicode_codepoint_pointer_and_token_straddling_attribution() -> None:
    assert await _copy_counts(
        " café",
        [
            FrontierSegment(kind="frontier", text=" caf"),
            CopySegment(kind="base", text="é", source_id=0, start=1, end=2),
        ],
    ) == (1, 1)

    base = FakeBase([["é😀x"]])
    frontier = FakeFrontier(
        [
            {"action": "sample", "prompt": "unicode"},
            {"action": "submit", "draft": '<copy gen=0 start=1 end=2/>'},
        ]
    )
    result = [
        event.model_dump(mode="json")
        async for event in run(RunRequest(brief="unicode"), base, frontier)
    ][-1]
    assert result["text"] == "😀"


@pytest.mark.asyncio
async def test_bad_pointer_feedback_and_sample_budget_exhaustion() -> None:
    base = FakeBase([["valid text"]])
    frontier = FakeFrontier(
        [
            {"action": "sample", "prompt": "first"},
            {"action": "sample", "prompt": "over budget"},
            {"action": "check_copy_rate", "draft": "<copy gen=9 start=0 end=2/>"},
            {"action": "submit", "draft": '<copy gen=0 start=0 end=5/>'},
        ]
    )
    events = [
        event.model_dump(mode="json")
        async for event in run(
            RunRequest(brief="task", sample_budget=1), base, frontier
        )
    ]
    assert len(base.calls) == 1
    assert events[-1]["text"] == "valid"
    assert "budget exhausted" in frontier.prompts[2]
    assert "Unknown gen source ID 9" in frontier.prompts[3]
    assert "checked" not in [event["type"] for event in events]
