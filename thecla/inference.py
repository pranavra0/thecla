from collections.abc import AsyncGenerator
from contextlib import aclosing
from dataclasses import dataclass
from os.path import expanduser, expandvars
from time import perf_counter
from typing import Protocol

from openai import AsyncOpenAI, omit
from openai.types import Completion, CompletionUsage
from openai.types.chat import (
    ChatCompletionChunk,
    ChatCompletionMessageParam,
    ChatCompletionStreamOptionsParam,
)
from openai.types.shared_params import ResponseFormatJSONObject, ResponseFormatJSONSchema
from pydantic import ValidationError
from tokenizers import Tokenizer

from .config import Context, Provider, Sampling, Settings


@dataclass(frozen=True)
class CompletionRequest:
    prompt: str
    max_tokens: int
    seed: int | None
    sampling: Sampling
    system: str | None = None
    json_mode: bool = False
    response_schema: dict[str, object] | None = None


@dataclass(frozen=True)
class Usage:
    input_tokens: int
    output_tokens: int


@dataclass(frozen=True)
class CompletionDelta:
    text: str = ""
    finish: str | None = None
    usage: Usage | None = None
    timings: "InferenceTimings | None" = None


class Generator(Protocol):
    def __call__(self, request: CompletionRequest, /) -> AsyncGenerator[CompletionDelta, None]: ...


@dataclass(frozen=True)
class TokenBudget:
    context: Context
    tokenizer: Tokenizer

    def count(self, text: str) -> int:
        return len(self.tokenizer.encode(text, add_special_tokens=False).ids)

    def prompt_limit(self, output_tokens: int, system: str | None = None) -> int:
        system_tokens = self.count(system) if system else 0
        return (
            self.context.window_tokens
            - self.context.reserved_tokens
            - output_tokens
            - system_tokens
        )


def load_budget(provider: Provider) -> TokenBudget | None:
    if provider.context is None:
        return None
    path = expanduser(expandvars(provider.context.tokenizer_file))
    try:
        return TokenBudget(provider.context, Tokenizer.from_file(path))
    except Exception as error:
        raise ValueError(f"Could not load the configured tokenizer file: {path}") from error


def check_context(request: CompletionRequest, budget: TokenBudget | None, stage: str) -> int | None:
    if budget is None:
        return None
    count = budget.count(request.prompt)
    limit = budget.prompt_limit(request.max_tokens, request.system)
    if count > limit:
        raise ValueError(
            f"The {stage} prompt needs {count:,} tokens. The model context window allows "
            f"{max(0, limit):,} input tokens with this output budget. "
            "Shorten the source, use selected excerpts, or lower the output limit."
        )
    return count


class InferenceTimings(Settings):
    prompt_n: int
    cache_n: int
    prompt_ms: float
    predicted_n: int
    predicted_ms: float


class CallMetrics(Settings):
    model: str
    revision: str | None
    base_url: str
    requested_tokens: int
    prompt_tokens_counted: int | None
    input_tokens: int | None
    output_tokens: int | None
    first_text_ms: float | None
    elapsed_ms: float
    estimated_usd: float | None
    finish: str
    timings: InferenceTimings | None = None


@dataclass
class InferenceCall:
    provider: Provider
    generate: Generator
    budget: TokenBudget | None = None
    metrics: CallMetrics | None = None

    async def stream(self, request: CompletionRequest, stage: str) -> AsyncGenerator[str, None]:
        counted = check_context(request, self.budget, stage)
        started = perf_counter()
        first = finish = usage = timings = None
        async with aclosing(self.generate(request)) as stream:
            async for delta in stream:
                if delta.finish is not None:
                    finish = delta.finish
                if delta.usage is not None:
                    usage = delta.usage
                if delta.timings is not None:
                    timings = delta.timings
                if delta.text:
                    if first is None:
                        first = (perf_counter() - started) * 1000
                    yield delta.text
        if finish is None:
            raise ValueError("The provider ended the stream before sending a finish reason.")
        rates = self.provider.input_usd_per_million, self.provider.output_usd_per_million
        price = None
        if usage is not None and rates[0] is not None and rates[1] is not None:
            price = (usage.input_tokens * rates[0] + usage.output_tokens * rates[1]) / 1_000_000
        self.metrics = CallMetrics(
            model=self.provider.model,
            revision=self.provider.revision,
            base_url=str(self.provider.base_url),
            requested_tokens=request.max_tokens,
            prompt_tokens_counted=counted,
            input_tokens=usage.input_tokens if usage else None,
            output_tokens=usage.output_tokens if usage else None,
            first_text_ms=first,
            elapsed_ms=(perf_counter() - started) * 1000,
            estimated_usd=price,
            finish=finish,
            timings=timings,
        )


def normalize(chunk: Completion | ChatCompletionChunk) -> CompletionDelta:
    usage: CompletionUsage | None = chunk.usage
    counts = Usage(usage.prompt_tokens, usage.completion_tokens) if usage else None
    raw = (chunk.model_extra or {}).get("timings")
    timings = None
    if isinstance(raw, dict):
        values = {key: raw.get(key) for key in InferenceTimings.model_fields}
        try:
            timings = InferenceTimings.model_validate(values)
        except ValidationError:
            pass
    if not chunk.choices:
        return CompletionDelta(usage=counts, timings=timings)
    choice = chunk.choices[0]
    value = (
        chunk.choices[0].text if isinstance(chunk, Completion) else chunk.choices[0].delta.content
    )
    return CompletionDelta(value or "", choice.finish_reason, counts, timings)


def openai_generator(client: AsyncOpenAI, provider: Provider) -> Generator:
    async def generate(request: CompletionRequest) -> AsyncGenerator[CompletionDelta, None]:
        sampling = request.sampling
        usage_options: ChatCompletionStreamOptionsParam = {"include_usage": True}
        stream_options = usage_options if provider.stream_usage else omit
        extra_body = (
            None if provider.cache_prompt is None else {"cache_prompt": provider.cache_prompt}
        )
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
                extra_body=extra_body,
            )
            async with stream:
                async for chunk in stream:
                    yield normalize(chunk)
        else:
            messages: list[ChatCompletionMessageParam] = []
            if request.system is not None:
                messages.append({"role": "system", "content": request.system})
            messages.append({"role": "user", "content": request.prompt})
            response_format: ResponseFormatJSONObject | ResponseFormatJSONSchema | None = None
            if request.response_schema is not None:
                response_format = {
                    "type": "json_schema",
                    "json_schema": {"name": "stage_response", "schema": request.response_schema},
                }
            elif request.json_mode:
                response_format = {"type": "json_object"}
            chat_stream = await client.chat.completions.create(
                model=provider.model,
                messages=messages,
                max_completion_tokens=request.max_tokens,
                seed=request.seed if request.seed is not None else omit,
                temperature=sampling.temperature,
                top_p=sampling.top_p,
                stop=list(sampling.stop) if sampling.stop else omit,
                response_format=response_format if response_format is not None else omit,
                stream=True,
                stream_options=stream_options,
                extra_body=extra_body,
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
