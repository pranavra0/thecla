from collections.abc import AsyncGenerator
from dataclasses import dataclass
from typing import Protocol

from openai import AsyncOpenAI, omit
from openai.types import Completion, CompletionUsage
from openai.types.chat import ChatCompletionChunk, ChatCompletionStreamOptionsParam

from .config import Provider, Sampling


@dataclass(frozen=True)
class CompletionRequest:
    prompt: str
    max_tokens: int
    seed: int | None
    sampling: Sampling


@dataclass(frozen=True)
class Usage:
    input_tokens: int
    output_tokens: int


@dataclass(frozen=True)
class CompletionDelta:
    text: str = ""
    finish: str | None = None
    usage: Usage | None = None


class Generator(Protocol):
    def __call__(self, request: CompletionRequest, /) -> AsyncGenerator[CompletionDelta, None]: ...


def normalize(chunk: Completion | ChatCompletionChunk) -> CompletionDelta:
    usage: CompletionUsage | None = chunk.usage
    counts = Usage(usage.prompt_tokens, usage.completion_tokens) if usage else None
    if not chunk.choices:
        return CompletionDelta(usage=counts)
    choice = chunk.choices[0]
    value = (
        chunk.choices[0].text if isinstance(chunk, Completion) else chunk.choices[0].delta.content
    )
    return CompletionDelta(value or "", choice.finish_reason, counts)


def openai_generator(client: AsyncOpenAI, provider: Provider) -> Generator:
    async def generate(request: CompletionRequest) -> AsyncGenerator[CompletionDelta, None]:
        sampling = request.sampling
        usage_options: ChatCompletionStreamOptionsParam = {"include_usage": True}
        stream_options = usage_options if provider.stream_usage else omit
        if provider.mode == "completion":
            stream = await client.completions.create(
                model=provider.model,
                prompt=request.prompt,
                max_tokens=request.max_tokens,
                seed=request.seed if request.seed is not None else omit,
                temperature=sampling.temperature,
                top_p=sampling.top_p,
                stop=list(sampling.stop) if sampling.stop else omit,
                stream=True,
                stream_options=stream_options,
            )
            async with stream:
                async for chunk in stream:
                    yield normalize(chunk)
        else:
            chat_stream = await client.chat.completions.create(
                model=provider.model,
                messages=[{"role": "user", "content": request.prompt}],
                max_completion_tokens=request.max_tokens,
                seed=request.seed if request.seed is not None else omit,
                temperature=sampling.temperature,
                top_p=sampling.top_p,
                stop=list(sampling.stop) if sampling.stop else omit,
                stream=True,
                stream_options=stream_options,
            )
            async with chat_stream:
                async for chat_chunk in chat_stream:
                    yield normalize(chat_chunk)

    return generate


def open_client(provider: Provider) -> AsyncOpenAI:
    return AsyncOpenAI(
        base_url=str(provider.base_url),
        api_key=provider.api_key(),
        timeout=provider.timeout_s,
        max_retries=0,
    )
