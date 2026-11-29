from __future__ import annotations

import json

import pytest

from thecla.halo import (
    CopySegment,
    FrontierSegment,
    HaloError,
    RunRequest,
    Segment,
    _copy_counts,
    run,
)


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
            RunRequest(brief="Write a scene", context="extra context", copy_from_brief=True),
            base, frontier,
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
async def test_duplicated_name_at_copy_boundary_gets_revision_feedback() -> None:
    passage = "Looking for handholds on the jar, Mukka"
    copy = f"<copy gen=0 c0=0 c1={len(passage)}/>"
    bad_draft = copy + "Mukka grabbed the jar."
    base = FakeBase([[passage]])
    frontier = FakeFrontier([
        {"action": "sample", "prompt": "The jar slid down the crater wall."},
        {"action": "check_copy_rate", "draft": bad_draft},
        {"action": "submit", "draft": bad_draft},
        {"action": "submit", "draft": copy + " grabbed the jar."},
    ])

    events = [event async for event in run(RunRequest(brief="Write a story"), base, frontier)]

    assert [event.type for event in events] == ["sampling", "samples", "result"]
    assert events[-1].model_dump()["text"] == passage + " grabbed the jar."
    assert events[-1].model_dump()["segments"][0]["text"] == passage
    for prompt in frontier.prompts[2:]:
        assert "A source boundary joins 'Mukka' to itself" in prompt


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


@pytest.mark.asyncio
async def test_positive_target_rejects_frontier_only_even_after_sampling() -> None:
    base = FakeBase([["The jar rattled."]])
    frontier = FakeFrontier([
        {"action": "submit", "draft": "A story from the frontier."},
        {"action": "sample", "prompt": "In the lunar dust,"},
        {"action": "submit", "draft": "The jar rattled."},
        {"action": "submit", "draft": "<copy gen=0 c0=0 c1=16/>"},
    ])
    events = [event async for event in run(RunRequest(brief="Write a moon story"), base, frontier)]

    assert [event.type for event in events] == ["sampling", "samples", "result"]
    assert events[-1].model_dump()["copy_rate"] == 1
    assert "Draft copied 0.0%" in frontier.prompts[1]
    assert "Draft copied 0.0%" in frontier.prompts[3]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("target", "draft"), [(0.0, "Original"), (0.7, "<copy user=1 c0=0 c1=8/>")]
)
async def test_direct_submissions_that_meet_target(target: float, draft: str) -> None:
    base = FakeBase([])
    frontier = FakeFrontier([{"action": "submit", "draft": draft}])
    request = RunRequest(brief="Write a title", context="Original", copy_target=target)
    events = [event async for event in run(request, base, frontier)]

    assert [event.type for event in events] == ["result"]
    assert events[-1].model_dump()["text"] == "Original"
    assert not base.calls


@pytest.mark.asyncio
async def test_below_target_sourced_draft_gets_a_revision_opportunity() -> None:
    base = FakeBase([["Moon."]])
    submit: dict[str, object] = {
        "action": "submit", "draft": "<copy gen=0 c0=0 c1=5/> What a long way from home."
    }
    frontier = FakeFrontier([{"action": "sample", "prompt": "Look up."}, submit, submit.copy()])
    events = [event async for event in run(RunRequest(brief="Write a story"), base, frontier)]

    assert [event.type for event in events] == ["sampling", "samples", "result"]
    assert 0 < events[-1].model_dump()["copy_rate"] < 0.7
    assert "Revise with relevant source passages" in frontier.prompts[-1]


@pytest.mark.asyncio
async def test_repeat_prefixes_cannot_exhaust_the_sample_budget() -> None:
    base = FakeBase([["A lighthouse.", " "], [" A lighthouse."]])
    frontier = FakeFrontier([
        {"action": "sample", "prompt": prompt}
        for prompt in ["The coastline", "The  coastline", "The\ncoastline"] * 2
    ])
    events = []
    with pytest.raises(HaloError, match="Generation stalled.*already been sampled twice"):
        async for event in run(RunRequest(brief="Write about the coast"), base, frontier):
            events.append(event)

    assert len(base.calls) == 2
    assert len(frontier.prompts) == 5
    assert events[1].model_dump()["samples"] == [{"id": 0, "text": "A lighthouse."}]
    assert events[3].model_dump()["samples"] == []
    assert "no new nonempty continuations" in frontier.prompts[2]


@pytest.mark.asyncio
async def test_sampling_pauses_until_frontier_provides_a_candidate() -> None:
    base = FakeBase([["A lighthouse."], ["The pier."], ["A fishing boat."]])
    frontier = FakeFrontier([
        {"action": "sample", "prompt": "Opening"},
        {"action": "sample", "prompt": "Another opening"},
        {"action": "sample", "prompt": "Ending"},
        {"action": "check_copy_rate", "draft": "<copy gen=0 c0=0 c1=13/>"},
        {"action": "sample", "prompt": "Ending"},
        {"action": "submit", "draft": "<copy gen=2 c0=0 c1=15/>"},
    ])
    request = RunRequest(brief="Write about the coast")
    events = [event async for event in run(request, base, frontier)]

    assert [event.type for event in events] == [
        "sampling", "samples", "sampling", "samples", "checked", "sampling", "samples", "result",
    ]
    assert "Sampling is paused" in frontier.prompts[2]
    assert "Check a candidate using existing sources" in frontier.prompts[3]
    assert events[-1].model_dump()["text"] == "A fishing boat."


@pytest.mark.asyncio
async def test_registry_resolves_cross_paragraph_unicode_range_and_reports_waste() -> None:
    passage = "  Café.  東京。\n\n  🌿 grows.  "
    base = FakeBase([[passage, passage, " ", "Another option."]])
    frontier = FakeFrontier([
        {"action": "sample", "prompt": "First words"},
        {"action": "submit", "draft": "<copy span=g0.p0s0 through=u1.p0s0/>"},
        {"action": "submit", "draft": "<copy span=g0.p0s0 through=g0.p1s0/>"},
    ])

    result = [
        event.model_dump()
        async for event in run(RunRequest(brief="A task.", context="A reference."), base, frontier)
    ][-1]

    assert "same source" in frontier.prompts[-1]
    assert result["text"] == "Café.  東京。\n\n  🌿 grows."
    assert result["segments"][0]["start"] == 2
    provenance = result["provenance"]
    assert provenance["base_token_fraction"] == provenance["exact_copied_byte_fraction"] == 1
    assert provenance["selected_spans"] == 1
    assert provenance["unused_samples"] == 1
    assert provenance["rejected_samples"] == 2
    assert provenance["sample_utilization_rate"] == 0.5


@pytest.mark.asyncio
async def test_overlapping_selections_count_output_bytes_and_mixed_token_shares() -> None:
    base = FakeBase([["café!"]])
    frontier = FakeFrontier([
        {"action": "sample", "prompt": "A greeting"},
        {
            "action": "submit",
            "draft": " caf<copy gen=0 c0=3 c1=4/><copy gen=0 start=3 end=5/>",
        },
    ])
    result = [
        event.model_dump() async for event in run(
            RunRequest(brief="A greeting", copy_target=0.5), base, frontier
        )
    ][-1]

    assert result["text"] == " caféé!"
    provenance = result["provenance"]
    assert result["copy_rate"] == 1.0
    assert provenance["exact_copied_byte_fraction"] == pytest.approx(5 / 9)
    token_share = provenance["base_token_fraction"] + provenance["frontier_token_fraction"]
    assert token_share == pytest.approx(1)
    assert provenance["boundary_straddling_tokens"] == 1
    assert provenance["selected_spans"] == 2
    assert provenance["mean_span_codepoints"] == provenance["median_span_codepoints"] == 1.5
    assert provenance["selected_samples"] == 1


@pytest.mark.asyncio
async def test_registry_keeps_checked_sources_within_input_budget() -> None:
    preferred = "Keep this passage with the checked draft."
    alternative = " ".join(f"alternative{i}" for i in range(600))
    base = FakeBase([[preferred], [alternative]])
    frontier = FakeFrontier([
        {"action": "sample", "prompt": "Opening", "max_tokens": 100},
        {"action": "check_copy_rate", "draft": "<copy span=g0.all/>"},
        {"action": "sample", "prompt": "Next section", "max_tokens": 100},
        {"action": "submit", "draft": "<copy span=g0.all/>"},
    ])
    result = [
        event.model_dump() async for event in run(
            RunRequest(brief="A brief", frontier_token_budget=1024, base_token_budget=150),
            base, frontier,
        )
    ][-1]

    assert [item[1:] for item in base.calls] == [(1, 1.05, 100), (1, 1.05, 50)]
    assert "GEN SOURCE 0" in frontier.prompts[-1]
    assert "GEN SOURCE 1" not in frontier.prompts[-1]
    assert "Sampling budget exhausted" in frontier.prompts[-1]
    assert result["base_tokens_reserved"] == 150
    assert result["max_frontier_prompt_tokens_estimated"] <= 1024


@pytest.mark.asyncio
async def test_oversized_required_material_fails_before_inference() -> None:
    base = FakeBase([])
    frontier = FakeFrontier([])
    request = RunRequest(brief="Write a summary", context="abc " * 2000, frontier_token_budget=1024)
    with pytest.raises(HaloError, match="above the 1,024-token input budget"):
        async for _ in run(request, base, frontier):
            pytest.fail("No event should precede the context error")
    assert frontier.prompts == []
    assert base.calls == []


@pytest.mark.asyncio
async def test_paper_strategy_uses_calibrated_defaults() -> None:
    base = FakeBase([["A passage."]])
    frontier = FakeFrontier([
        {"action": "sample", "prompt": "An opening"},
        {"action": "submit", "draft": "<copy gen=0 start=0 end=10/>"},
    ])
    _ = [
        event async for event in run(RunRequest(brief="Write a draft", strategy="paper"),
                                     base, frontier)
    ]
    assert base.calls == [("An opening", 1, 1.1, 200)]
    assert "Defaults: n=1, temperature=1.1, max_tokens=200." in frontier.prompts[0]


@pytest.mark.asyncio
async def test_registry_does_not_copy_brief_and_allows_shortfall_after_sampling() -> None:
    base = FakeBase([["An irrelevant continuation."]])
    frontier = FakeFrontier([
        {"action": "sample", "prompt": "The lighthouse"},
        {"action": "submit", "draft": "<copy user=0 c0=0 c1=5/>"},
        {"action": "submit", "draft": "The keeper brought the dog home."},
        {"action": "submit", "draft": "The keeper carried the dog home."},
    ])
    request = RunRequest(brief="Write about a dog", sample_budget=1)
    events = [event.model_dump() async for event in run(request, base, frontier)]

    assert "USER SOURCE 0 (" not in frontier.prompts[0]
    assert "Unknown user source ID 0" in frontier.prompts[2]
    assert "Revise with relevant source passages" in frontier.prompts[3]
    assert events[-1]["text"] == "The keeper carried the dog home."
    assert events[-1]["copy_rate"] == 0
    assert events[-1]["provenance"]["frontier_token_fraction"] == 1


@pytest.mark.asyncio
async def test_registry_retries_directly_after_repeated_bad_pointers_on_exhaustion() -> None:
    base = FakeBase([["An irrelevant continuation."]])
    frontier = FakeFrontier([
        {"action": "sample", "prompt": "The lighthouse"},
        {"action": "submit", "draft": "<copy span=u1.p0/>"},
        {"action": "submit", "draft": "<copy user=1 c0=0 c1=3/>"},
        {"action": "submit", "draft": "The lighthouse keeper found the dog."},
    ])
    request = RunRequest(brief="Write about a dog", sample_budget=1)
    result = [event.model_dump() async for event in run(request, base, frontier)][-1]

    assert "Use no copy pointers" in frontier.prompts[-1]
    assert "COPY SOURCES" not in frontier.prompts[-1]
    assert result["sample_calls"] == 1
    assert result["copy_rate"] == 0


@pytest.mark.asyncio
async def test_zero_target_cannot_sample_or_submit_copy_pointers() -> None:
    base = FakeBase([])
    frontier = FakeFrontier([
        {"action": "sample", "prompt": "A greeting"},
        {"action": "submit", "draft": "<copy user=1 c0=0 c1=7/>"},
        {"action": "submit", "draft": "Welcome"},
    ])
    request = RunRequest(brief="Write a greeting", context="Welcome", copy_target=0)
    result = [event.model_dump() async for event in run(request, base, frontier)][-1]

    assert not base.calls
    assert all("Use no copy pointers" in prompt for prompt in frontier.prompts)
    assert result["text"] == "Welcome"
    assert result["copy_rate"] == 0


@pytest.mark.asyncio
async def test_frontier_only_candidate_reopens_registry_sampling() -> None:
    base = FakeBase([["A lender."], ["A receipt."], ["Water rose over his boots."]])
    frontier = FakeFrontier([
        {"action": "sample", "prompt": "Rain at the flooded bank"},
        {"action": "sample", "prompt": "He stood by the river"},
        {"action": "submit", "draft": "Rain flooded the footpath."},
        {"action": "sample", "prompt": "He followed the water down the footpath."},
        {"action": "submit", "draft": "<copy span=g2.p0s0/>"},
    ])
    results = [event async for event in run(RunRequest(brief="Write a scene"), base, frontier)]

    assert "Sampling is open again" in frontier.prompts[3]
    assert len(base.calls) == 3
    assert results[-1].model_dump()["text"] == "Water rose over his boots."
    assert results[-1].model_dump()["fallback_reason"] is None


@pytest.mark.asyncio
async def test_staged_prefix_uses_prior_prose_and_invalid_revision_keeps_source() -> None:
    class ScriptedFrontier:
        def __init__(self) -> None:
            self.replies = iter([
                {
                    "requirements": ["Two paragraphs"],
                    "units": [
                        {"objective": "Begin", "anchor": "At the ferry dock, Nessa"},
                        {"objective": "End", "anchor": "Back on the ferry, Nessa"},
                    ],
                },
                {
                    "parts": [{"text": None, "span": "g0.p0s0", "through": None}],
                    "omission_reason": None,
                },
                {
                    "parts": [
                        {"text": "Nessa tightened the latch.", "span": None, "through": None},
                    ],
                    "omission_reason": None,
                },
                {"text": "<copy span=g53.p0s0/>"},
                {"text": "<copy span=g53.p0s0/>"},
            ])

        async def decide(self, prompt: str, output_schema: dict[str, object]) -> str:
            return json.dumps(next(self.replies))

    base = FakeBase([["Nessa touched the rail.\n\nUnrelated text."], [""]])
    events = [
        event async for event in run(
            RunRequest(brief="Write two paragraphs.", strategy="staged",
                       base_token_budget=100),
            base, ScriptedFrontier(),
        )
    ]

    assert base.calls[1][0] == "Nessa touched the rail.\n\nBack on the ferry, Nessa"
    result = events[-1].model_dump()
    assert result["text"] == "Nessa touched the rail.\n\nNessa tightened the latch."
    assert result["segments"][0]["kind"] == "base"
    assert result["base_tokens_reserved"] == 100


def test_revision_retains_lineage_for_unchanged_unique_source_passages() -> None:
    from thecla.staged import _retain_copied_spans

    line = "the dog ran up the steps to him."
    selected = CopySegment(kind="base", text=line, source_id=4, start=1, end=len(line) + 1)
    before = [FrontierSegment(kind="frontier", text="When the door opened,"), selected]
    revised = f"When the door opened, {line}"
    after: list[Segment] = [FrontierSegment(kind="frontier", text=revised)]

    segments, retained = _retain_copied_spans(
        "".join(s.text for s in before), before, revised, after
    )
    assert retained == 1
    assert segments[-1] is selected
    assert "".join(segment.text for segment in segments) == revised


def test_selective_revision_patches_exact_markup_and_rejects_ambiguous_edits() -> None:
    from thecla.staged import Edit, Revision

    before = "opened the door,<copy span=g0.p0s0/>"
    fixed = Revision(edits=[Edit(before=",<copy", after=", <copy", reason="Spacing")])
    assert fixed.apply(before) == "opened the door, <copy span=g0.p0s0/>"
    with pytest.raises(ValueError, match="match exactly one"):
        fixed.apply(f"{before} and {before}")


@pytest.mark.asyncio
async def test_registry_rejects_offsets_that_leave_word_fragments_in_bullets() -> None:
    base = FakeBase([])
    source = "It serves 42 households."
    frontier = FakeFrontier([
        {"action": "submit", "draft": "- <copy user=1 c0=4 c1=24/>"},
        {"action": "submit", "draft": "- <copy span=u1.p0s0/>"},
    ])

    events = [
        event async for event in run(
            RunRequest(brief="Summarize as a bullet.", context=source), base, frontier
        )
    ]
    assert "cut a word" in frontier.prompts[1]
    assert events[-1].model_dump()["text"] == f"- {source}"
    assert not base.calls


def test_staged_join_rejects_duplicate_spaces_and_periods_at_copy_boundaries() -> None:
    from thecla.staged import _source_join_issue

    sample = " takes space."
    copied = CopySegment(kind="base", text=sample, source_id=0, start=0, end=len(sample))
    assert _source_join_issue([FrontierSegment(kind="frontier", text="An index "), copied])
    assert _source_join_issue([copied, FrontierSegment(kind="frontier", text=".")])
    assert _source_join_issue([copied, FrontierSegment(kind="frontier", text="..")]) is None
