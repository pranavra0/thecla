import asyncio
from collections.abc import AsyncGenerator

import pytest
from pydantic import ValidationError

from thecla.config import PipelineConfig, Prompt, Sampling
from thecla.document import WritingRequest, prepare_document
from thecla.inference import CompletionDelta, CompletionRequest
from thecla.pipeline import Assembled, Completed, Started, Text, build_pipeline


@pytest.mark.parametrize(("source", "target"), [("aaa", "aa"), ("One.", "Two.")])
def test_target_must_be_unique(source: str, target: str) -> None:
    with pytest.raises(ValueError, match="exactly once"):
        prepare_document(WritingRequest(prompt="Fix this.", source=source, target=target))


def test_locked_revision_preserves_non_target_bytes() -> None:
    before = "  Åse checked the tram.\r\n"
    target = "\t The regular slots was empty.  "
    after = "\r\n\r\nShe noted it in the log.\r\n"
    original = before + target + after
    request = WritingRequest(
        prompt="Fix subject–verb agreement.",
        task="copyedit",
        source=original,
        target=target,
        max_output_tokens=32,
    )

    async def generate(call: CompletionRequest) -> AsyncGenerator[CompletionDelta, None]:
        assert call.max_tokens == 32
        assert original in call.prompt
        assert call.prompt.endswith("Excerpt to replace\n\nThe regular slots was empty.")
        yield CompletionDelta("  The regular slots were empty.\n")
        yield CompletionDelta(finish="stop")

    async def run() -> None:
        config = PipelineConfig(prompt=Prompt(template="$brief"), assembly="strip")
        events = [event async for event in build_pipeline(config, generate).run(request)]
        assert isinstance(events[0], Started)
        assert events[0].disclosure == "AI-assisted revision"
        assert not any(isinstance(event, Text) for event in events)
        replacement, done = events[-2:]
        assert isinstance(replacement, Assembled)
        assert (
            replacement.text.encode()
            == (before + "\t The regular slots were empty.  " + after).encode()
        )
        assert isinstance(done, Completed)
        assert done.source_use is not None
        assert done.source_use.source_chars == len(original)

    asyncio.run(run())


@pytest.mark.parametrize("finish", ["length", None])
def test_interrupted_revision_never_emits_an_edit(finish: str | None) -> None:
    async def generate(_: CompletionRequest) -> AsyncGenerator[CompletionDelta, None]:
        yield CompletionDelta("Test output")
        yield CompletionDelta(finish=finish)

    async def run() -> None:
        request = WritingRequest(prompt="Rewrite this.", source="Old text.", target="Old")
        pipeline = build_pipeline(PipelineConfig(sampling=Sampling(max_tokens=2)), generate)
        events = []
        with pytest.raises(ValueError, match="did not finish|finish reason"):
            async for event in pipeline.run(request):
                events.append(type(event))
        assert events == [Started]

    asyncio.run(run())


def test_selection_keeps_exact_distant_source_and_ending() -> None:
    evidence = "The hyacinth jar contains the letter.\r\n\r\n"
    filler = "Batches carry a replay notice along the outer seal. " * 35
    ending = "With the clerk away, Ena turned the key.\r\n"
    source = evidence + "\r\n\r\n".join(filler for _ in range(25)) + "\r\n\r\n" + ending
    request = WritingRequest(
        prompt="Continue with Ena naming the contents of the hyacinth jar.",
        task="continue",
        source=source,
        context_mode="selective",
    )
    use = prepare_document(request).source_use
    assert use is not None
    assert use.spans[0].start == 0
    assert use.spans[-1].end == len(source)
    assert sum(span.end - span.start for span in use.spans) < len(source)
    brief = prepare_document(request).brief
    assert evidence in brief and ending in brief


def test_reference_only_replacement_hides_the_draft_and_keeps_its_bytes() -> None:
    left = "Archive header.\r\n"
    target = "Unapproved time is noon."
    right = "\r\n  Closing credits.\r\n"
    source = left + target + right
    references = "Signed plan. Today's session begins at two in the Map Room."
    request = WritingRequest(
        prompt="Write the current time as one sentence.",
        source=source,
        target=target,
        references=references,
        context_mode="references",
    )
    document = prepare_document(request)
    assert references in document.brief
    assert target not in document.brief
    assert "Archive header" not in document.brief
    assert document.source_use is not None
    assert document.source_use.mode == "references"
    assert document.source_use.spans == ()
    assert (
        document.replace(source, "Today's session begins at two.").encode()
        == (left + "Today's session begins at two." + right).encode()
    )


def test_reference_only_replacement_requires_reference_text() -> None:
    with pytest.raises(ValidationError, match="reference text"):
        WritingRequest(
            prompt="Rewrite this excerpt.",
            source="Original.",
            target="Original.",
            context_mode="references",
        )
