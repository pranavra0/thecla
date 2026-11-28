import asyncio
from collections.abc import AsyncGenerator
from contextlib import aclosing
from pathlib import Path

import pytest
from pydantic import ValidationError
from tokenizers import Tokenizer, models, pre_tokenizers

from thecla.config import Context, InstructionStage, PipelineConfig, Prompt, Provider, Sampling
from thecla.inference import CompletionDelta, CompletionRequest, Usage
from thecla.pipeline import (
    Assembled,
    Completed,
    PipelineInference,
    Text,
    WritingRequest,
    build_pipeline,
)
from thecla.stages import Assessment, Criterion, DraftPatch, Instruction, TextEdit


def test_patch_uses_original_offsets_and_preserves_other_text() -> None:
    patch = DraftPatch(
        edits=(
            TextEdit(old="workers was", new="workers were"),
            TextEdit(old="The the", new="The"),
        )
    )
    assert patch.apply("The the tray is here.\n\nThe workers was late.\n") == (
        "The tray is here.\n\nThe workers were late.\n"
    )


@pytest.mark.parametrize(
    "edits",
    [
        (TextEdit(old="one", new="two"), TextEdit(old="missing", new="found")),
        (TextEdit(old="one", new="two"), TextEdit(old="aa", new="a")),
        (TextEdit(old="one", new="two"), TextEdit(old="one aaa", new="two a")),
        (TextEdit(old="one aaa", new=""),),
    ],
)
def test_invalid_patch_leaves_entire_draft_intact(edits: tuple[TextEdit, ...]) -> None:
    assert DraftPatch(edits=edits).apply("one aaa") == "one aaa"


def test_rolling_preserves_text_and_measures_every_call() -> None:
    requests: list[CompletionRequest] = []

    async def generate(request: CompletionRequest) -> AsyncGenerator[CompletionDelta, None]:
        requests.append(request)
        first = len(requests) == 1
        yield CompletionDelta("one " if first else "two")
        yield CompletionDelta(finish="length" if first else "stop")
        yield CompletionDelta(usage=Usage(5 if first else 7, 2 if first else 1))

    config = PipelineConfig(
        stages=("compile", "generate", "continue", "assemble", "evaluate"),
        prompt=Prompt(template="$brief\n"),
        sampling=Sampling(max_tokens=6, chunk_tokens=4, seed=17),
        provider=Provider(input_usd_per_million=2, output_usd_per_million=3),
    )
    pipeline = build_pipeline(config, generate)

    async def run() -> None:
        events = [event async for event in pipeline.run(WritingRequest(prompt="Brief"))]
        assert "".join(event.text for event in events if isinstance(event, Text)) == "one two"
        assert [(r.prompt, r.max_tokens, r.seed) for r in requests] == [
            ("Brief\n", 4, 17),
            ("Brief\none ", 2, 18),
        ]
        done = events[-1]
        assert isinstance(done, Completed)
        assert done.metrics.input_tokens == 12
        assert done.metrics.output_tokens == 3
        assert done.metrics.estimated_usd == pytest.approx(0.000033)

    asyncio.run(run())


def test_closing_pipeline_closes_provider() -> None:
    closed = False

    async def generate(_request: CompletionRequest) -> AsyncGenerator[CompletionDelta, None]:
        nonlocal closed
        try:
            yield CompletionDelta("first")
            yield CompletionDelta("second")
        finally:
            closed = True

    async def run() -> None:
        pipeline = build_pipeline(PipelineConfig(), generate)
        async with aclosing(pipeline.run(WritingRequest(prompt="Brief"))) as stream:
            await anext(stream)
            assert isinstance(await anext(stream), Text)
        assert closed

    asyncio.run(run())


def test_provider_eof_without_finish_fails() -> None:
    async def generate(_request: CompletionRequest) -> AsyncGenerator[CompletionDelta, None]:
        yield CompletionDelta("partial")

    async def run() -> None:
        pipeline = build_pipeline(PipelineConfig(), generate)
        with pytest.raises(ValueError, match="finish reason"):
            async for _ in pipeline.run(WritingRequest(prompt="Brief")):
                pass

    asyncio.run(run())


def test_continuation_order_does_not_accept_chat() -> None:
    with pytest.raises(ValidationError, match="Continue requires native completion"):
        PipelineConfig(
            stages=("compile", "generate", "continue", "assemble"),
            provider=Provider(mode="chat"),
        )


def test_rolling_fits_next_model_and_preserves_full_unicode_draft(tmp_path: Path) -> None:
    tokenizer = Tokenizer(models.WordLevel({"[UNK]": 0}, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.Split("", behavior="isolated")
    path = tmp_path / "tokenizer.json"
    tokenizer.save(str(path))
    continuation_provider = Provider(
        model="next",
        context=Context(tokenizer_file=str(path), window_tokens=10, reserved_tokens=1),
    )

    async def generate(request: CompletionRequest) -> AsyncGenerator[CompletionDelta, None]:
        assert request.prompt == "Brief"
        yield CompletionDelta("語字á🎼")
        yield CompletionDelta(finish="length", usage=Usage(5, 4))

    async def continuation(request: CompletionRequest) -> AsyncGenerator[CompletionDelta, None]:
        assert request.prompt == "Briefá🎼"
        assert request.max_tokens == 2
        yield CompletionDelta("末.")
        yield CompletionDelta(finish="stop", usage=Usage(7, 2))

    config = PipelineConfig(
        stages=("compile", "generate", "continue", "assemble"),
        provider=Provider(model="first"),
        continuation_provider=continuation_provider,
        prompt=Prompt(template="$brief"),
        sampling=Sampling(max_tokens=6, chunk_tokens=4),
    )

    async def run() -> None:
        pipeline = build_pipeline(
            config, generate, PipelineInference(continue_generate=continuation)
        )
        events = [event async for event in pipeline.run(WritingRequest(prompt="Brief"))]
        assert "".join(event.text for event in events if isinstance(event, Text)) == "語字á🎼末."
        done = events[-1]
        assert isinstance(done, Completed)
        assert [call.model for stage in done.metrics.stages for call in stage.inference] == [
            "first",
            "next",
        ]
        assert done.metrics.stages[2].inference[0].prompt_tokens_counted == 7

    asyncio.run(run())


def test_instruction_compiler_preserves_opening_and_records_its_inference() -> None:
    compiler = InstructionStage(
        provider=Provider(
            mode="chat", model="editor", input_usd_per_million=1, output_usd_per_million=2
        )
    )
    provider = Provider(model="writer", input_usd_per_million=3, output_usd_per_million=4)

    async def compile_model(request: CompletionRequest) -> AsyncGenerator[CompletionDelta, None]:
        assert request.system and request.json_mode and request.prompt == "Use only these facts."
        yield CompletionDelta(
            '{"form":"Letter","requirements":["Use the facts"],"outline":[],"opening":"Dear Jo,"}'
        )
        yield CompletionDelta(finish="stop", usage=Usage(100, 50))

    async def generate(request: CompletionRequest) -> AsyncGenerator[CompletionDelta, None]:
        assert "Use only these facts." in request.prompt
        assert request.prompt.endswith("Dear Jo,\n\n")
        yield CompletionDelta("We found it.")
        yield CompletionDelta(finish="stop", usage=Usage(20, 5))

    async def run() -> None:
        config = PipelineConfig(provider=provider, compiler=compiler)
        pipeline = build_pipeline(
            config, generate, PipelineInference(compiler=Instruction(compiler, compile_model, None))
        )
        request = WritingRequest(prompt="Use only these facts.")
        events = [event async for event in pipeline.run(request)]
        assert "".join(event.text for event in events if isinstance(event, Text)) == (
            "Dear Jo,\n\nWe found it."
        )
        done = events[-1]
        assert isinstance(done, Completed)
        assert done.document_context and done.document_context.opening == "Dear Jo,"
        assert done.metrics.calls == 2
        assert done.metrics.estimated_usd == pytest.approx(0.00028)

    asyncio.run(run())


@pytest.mark.parametrize("editor_system", [None, "Verify the bill against the brief."])
def test_editor_and_evaluator_have_independent_calls(editor_system: str | None) -> None:
    editor = InstructionStage(provider=Provider(mode="chat", model="editor"))
    judge = InstructionStage(provider=Provider(mode="chat", model="judge"), json_mode="schema")

    async def generate(_request: CompletionRequest) -> AsyncGenerator[CompletionDelta, None]:
        yield CompletionDelta("The the bill is $45.")
        yield CompletionDelta(finish="stop", usage=Usage(13, 7))

    async def edit(request: CompletionRequest) -> AsyncGenerator[CompletionDelta, None]:
        assert "The the bill is $45." in request.prompt
        if editor_system is not None:
            assert request.system == editor_system
        yield CompletionDelta('{"draft":"The bill is $45."}')
        yield CompletionDelta(finish="stop", usage=Usage(38, 14))

    async def evaluate(request: CompletionRequest) -> AsyncGenerator[CompletionDelta, None]:
        assert "The bill is $45." in request.prompt
        assert "The the bill" not in request.prompt
        assert request.response_schema
        yield CompletionDelta(
            '{"quality":4,"judgments":{"cost":{"passed":true,"block":1,'
            '"reason":"The amount is correct."}}}'
        )
        yield CompletionDelta(finish="stop", usage=Usage(45, 35))

    async def run() -> None:
        pipeline = build_pipeline(
            PipelineConfig(assembler=editor, assembler_system=editor_system, evaluator=judge),
            generate,
            PipelineInference(
                assembler=Instruction(editor, edit, None),
                evaluator=Instruction(judge, evaluate, None),
            ),
        )
        request = WritingRequest(
            prompt="Write the notice with the $45 amount.",
            criteria=(Criterion(id="cost", instruction="Use $45.", dimension="factual"),),
        )
        events = [event async for event in pipeline.run(request)]
        assert events[-2] == Assembled(text="The bill is $45.")
        done = events[-1]
        assert isinstance(done, Completed)
        assert isinstance(done.evaluation, Assessment) and done.evaluation.judgments[0].passed
        assert done.evaluation.judgments[0].evidence == "The bill is $45."
        assert [call.model for stage in done.metrics.stages for call in stage.inference] == [
            "local-base",
            "editor",
            "judge",
        ]

    asyncio.run(run())


def test_chat_writer_receives_a_separate_system_message() -> None:
    async def generate(request: CompletionRequest) -> AsyncGenerator[CompletionDelta, None]:
        assert request.system == "Return only the edited passage."
        assert request.prompt == "Copyedit this.\n\nThe lights was on."
        yield CompletionDelta("The lights were on.", finish="stop")

    config = PipelineConfig(
        provider=Provider(mode="chat"),
        prompt=Prompt(template="$brief", system="Return only the edited passage."),
    )

    async def run() -> None:
        pipeline = build_pipeline(config, generate)
        request = WritingRequest(prompt="Copyedit this.\n\nThe lights was on.")
        events = [event async for event in pipeline.run(request)]
        assert isinstance(events[-1], Completed)
        assert "".join(event.text for event in events if isinstance(event, Text)) == (
            "The lights were on."
        )

    asyncio.run(run())
