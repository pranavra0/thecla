from collections.abc import AsyncGenerator, Awaitable, Callable
from contextlib import aclosing
from dataclasses import dataclass
from string import Template
from time import perf_counter
from typing import Annotated, Literal, Protocol

from pydantic import StringConstraints

from .config import PipelineConfig, Prompt, Settings
from .inference import CompletionRequest, Generator, Usage

DISCLOSURE = "AI-generated text"
Brief = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=12000)]


class WritingRequest(Settings):
    prompt: Brief


class Metrics(Settings):
    calls: int
    input_tokens: int | None
    output_tokens: int | None
    first_text_ms: float | None
    generation_ms: float
    total_ms: float
    estimated_usd: float | None
    finish: str | None


class Started(Settings):
    type: Literal["start"] = "start"
    disclosure: str = DISCLOSURE
    model: str


class Text(Settings):
    type: Literal["text"] = "text"
    text: str


class Assembled(Settings):
    type: Literal["replace"] = "replace"
    text: str


class Completed(Settings):
    type: Literal["done"] = "done"
    metrics: Metrics
    evaluation: dict[str, float] | None


class Failed(Settings):
    type: Literal["error"] = "error"
    message: str


Event = Started | Text | Assembled | Completed | Failed


@dataclass(frozen=True)
class Progress:
    draft: str
    calls: int
    requested_tokens: int
    finish: str | None


class Continuation(Protocol):
    def __call__(self, compiled: str, progress: Progress, /) -> str | None: ...


Compiler = Callable[[WritingRequest], Awaitable[str]]
Assembly = Callable[[str], str]
Evaluation = Callable[[WritingRequest, str], Awaitable[dict[str, float]]]


def compile_with(prompt: Prompt) -> Compiler:
    template = Template(prompt.template)

    async def compile_prompt(request: WritingRequest) -> str:
        return template.substitute(
            brief=request.prompt, opening=prompt.opening, example=prompt.example
        )

    return compile_prompt


def rolling(tail_chars: int, max_prompt_bytes: int) -> Continuation:
    def next_prompt(compiled: str, progress: Progress) -> str | None:
        if progress.finish != "length" or not progress.draft:
            return None
        available = max_prompt_bytes - len(compiled.encode())
        if available <= 0:
            return None
        suffix = progress.draft[-tail_chars:].encode()[-available:].decode(errors="ignore")
        return compiled + suffix if suffix else None

    return next_prompt


async def basic_evaluation(_request: WritingRequest, draft: str) -> dict[str, float]:
    return {"words": float(len(draft.split()))}


def identity(draft: str) -> str:
    return draft


@dataclass(frozen=True)
class Pipeline:
    config: PipelineConfig
    compile: Compiler
    generate: Generator
    continue_from: Continuation
    assemble: Assembly
    evaluate: Evaluation

    async def run(self, request: WritingRequest) -> AsyncGenerator[Event, None]:
        config = self.config
        started = perf_counter()
        yield Started(model=config.provider.model)

        compiled = await self.compile(request)
        if not compiled.strip():
            raise ValueError("The compiled prompt is empty.")
        sampling = config.sampling
        uses_rolling = "continue" in config.stages
        max_per_call = sampling.chunk_tokens if uses_rolling else sampling.max_tokens
        text_parts: list[str] = []
        usages: list[Usage] = []
        first_text_ms = None
        requested_tokens = 0
        calls = 0
        finish = None
        next_prompt: str | None = compiled
        generation_started = perf_counter()

        # Generate always makes the first call. Continue makes subsequent calls only on truncation.
        while next_prompt is not None and requested_tokens < sampling.max_tokens:
            if len(next_prompt.encode()) > config.max_prompt_bytes:
                raise ValueError("Compiled prompt exceeds this pipeline's byte limit.")
            budget = min(max_per_call, sampling.max_tokens - requested_tokens)
            seed = None if sampling.seed is None else (sampling.seed + calls) % (2**31)
            completion = CompletionRequest(next_prompt, budget, seed, sampling)
            calls += 1
            requested_tokens += budget
            finish = None
            usage = None
            part_start = len(text_parts)
            async with aclosing(self.generate(completion)) as stream:
                async for delta in stream:
                    if delta.text:
                        if first_text_ms is None:
                            first_text_ms = (perf_counter() - started) * 1000
                        text_parts.append(delta.text)
                        yield Text(text=delta.text)
                    if delta.finish is not None:
                        finish = delta.finish
                    if delta.usage is not None:
                        usage = delta.usage

            if finish is None:
                raise ValueError("The provider ended the stream before sending a finish reason.")
            if usage is not None:
                usages.append(usage)
            if (
                not uses_rolling
                or requested_tokens == sampling.max_tokens
                or len(text_parts) == part_start
            ):
                break
            progress = Progress("".join(text_parts), calls, requested_tokens, finish)
            next_prompt = self.continue_from(compiled, progress)

        generation_ms = (perf_counter() - generation_started) * 1000
        draft = "".join(text_parts)
        if not draft.strip():
            raise ValueError("The model returned no text.")
        evaluation = None
        for stage in config.stages[3 if uses_rolling else 2 :]:
            if stage == "assemble":
                assembled = self.assemble(draft)
                if assembled != draft:
                    yield Assembled(text=assembled)
                draft = assembled
            elif stage == "evaluate":
                evaluation = await self.evaluate(request, draft)

        input_tokens = output_tokens = None
        cost = None
        if calls == len(usages):
            input_tokens = sum(usage.input_tokens for usage in usages)
            output_tokens = sum(usage.output_tokens for usage in usages)
            input_price = config.provider.input_usd_per_million
            output_price = config.provider.output_usd_per_million
            if input_price is not None and output_price is not None:
                cost = (input_tokens * input_price + output_tokens * output_price) / 1_000_000
        yield Completed(
            metrics=Metrics(
                calls=calls,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                first_text_ms=first_text_ms,
                generation_ms=generation_ms,
                total_ms=(perf_counter() - started) * 1000,
                estimated_usd=cost,
                finish=finish,
            ),
            evaluation=evaluation,
        )


def build_pipeline(config: PipelineConfig, generate: Generator) -> Pipeline:
    return Pipeline(
        config,
        compile_with(config.prompt),
        generate,
        rolling(config.tail_chars, config.max_prompt_bytes),
        str.strip if config.assembly == "strip" else identity,
        basic_evaluation,
    )
