import asyncio
from collections.abc import AsyncGenerator
from contextlib import aclosing

import pytest
from pydantic import ValidationError

from thecla.config import PipelineConfig, Prompt, Provider, Sampling
from thecla.inference import CompletionDelta, CompletionRequest, Usage
from thecla.pipeline import Completed, Text, WritingRequest, build_pipeline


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
