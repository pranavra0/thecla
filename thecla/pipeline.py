from collections.abc import AsyncGenerator, Awaitable, Callable, Iterable
from contextlib import AsyncExitStack, aclosing, asynccontextmanager
from dataclasses import dataclass
from string import Template
from time import perf_counter
from typing import Literal, Protocol

from .config import InstructionStage, PipelineConfig, Prompt, Provider, Settings, Stage
from .document import Brief as Brief
from .document import SourceUse, prepare_document
from .document import WritingRequest as WritingRequest
from .inference import (
    CallMetrics,
    CompletionRequest,
    Generator,
    InferenceCall,
    TokenBudget,
    load_budget,
    open_client,
    openai_generator,
)
from .stages import (
    ASSEMBLY_SYSTEM,
    BRIEFING_SYSTEM,
    COMPILER_SYSTEM,
    PATCH_SYSTEM,
    AssembledDraft,
    Assessment,
    Briefing,
    Criterion,
    DocumentContext,
    DraftPatch,
    Instruction,
)

DISCLOSURE = "AI-generated text"


class StageMetrics(Settings):
    stage: Stage
    elapsed_ms: float
    inference: tuple[CallMetrics, ...] = ()


class Metrics(Settings):
    calls: int
    input_tokens: int | None
    output_tokens: int | None
    first_text_ms: float | None
    generation_ms: float
    total_ms: float
    estimated_usd: float | None
    finish: str | None
    stages: tuple[StageMetrics, ...] = ()
    opening_words: int = 0
    opening_tokens: int | None = None
    rolling_omitted_chars: int = 0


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
    evaluation: dict[str, float] | Assessment | None
    document_context: DocumentContext | None = None
    briefing: Briefing | None = None
    source_use: SourceUse | None = None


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
    next_tokens: int = 0


class Continuation(Protocol):
    def __call__(self, compiled: str, progress: Progress, /) -> str | None: ...


@dataclass(frozen=True)
class Compiled:
    prefix: str
    opening: str = ""
    document_context: DocumentContext | None = None
    inference: tuple[CallMetrics, ...] = ()
    briefing: Briefing | None = None


Compiler = Callable[[WritingRequest], Awaitable[str | Compiled]]
Assembly = Callable[[str], str]
Editor = Callable[[WritingRequest, str], Awaitable[tuple[str, CallMetrics]]]


@dataclass(frozen=True)
class Evaluated:
    assessment: Assessment
    inference: tuple[CallMetrics, ...] = ()


Evaluation = Callable[[WritingRequest, str], Awaitable[dict[str, float] | Evaluated]]


def compile_with(prompt: Prompt) -> Compiler:
    template = Template(prompt.template)

    async def compile_prompt(request: WritingRequest) -> str:
        return template.substitute(
            brief=request.prompt, opening=prompt.opening, example=prompt.example
        )

    return compile_prompt


def compile_with_instruction(instruction: Instruction, system: str) -> Compiler:
    async def compile_prompt(request: WritingRequest) -> Compiled:
        document, metric = await instruction.ask(system, request.prompt, DocumentContext, "compile")
        return Compiled(
            document.prefix(request.prompt), document.opening + "\n\n", document, (metric,)
        )

    return compile_prompt


def brief_with_instruction(prompt: Prompt, instruction: Instruction, system: str) -> Compiler:
    template = Template(prompt.template)

    async def compile_prompt(request: WritingRequest) -> Compiled:
        briefing, metric = await instruction.ask(system, request.prompt, Briefing, "compile")
        notes = "\n".join(f"- {note}" for note in briefing.notes)
        brief = request.prompt
        if notes:
            brief += f"\n\nPrewriting notes (check against the brief above):\n{notes}"
        prefix = template.substitute(brief=brief, opening=prompt.opening, example=prompt.example)
        return Compiled(prefix, inference=(metric,), briefing=briefing)

    return compile_prompt


def edit_with_instruction(instruction: Instruction, system: str = ASSEMBLY_SYSTEM) -> Editor:
    async def edit(request: WritingRequest, draft: str) -> tuple[str, CallMetrics]:
        value, metric = await instruction.ask(
            system,
            f"Brief\n\n{request.prompt}\n\nDraft\n\n{draft}",
            AssembledDraft,
            "assemble",
        )
        return value.draft, metric

    return edit


def patch_with_instruction(instruction: Instruction, system: str = PATCH_SYSTEM) -> Editor:
    async def edit(request: WritingRequest, draft: str) -> tuple[str, CallMetrics]:
        patch, metric = await instruction.ask(
            system, f"Brief\n\n{request.prompt}\n\nDraft\n\n{draft}", DraftPatch, "assemble"
        )
        return patch.apply(draft), metric

    return edit


def evaluate_with_instruction(instruction: Instruction) -> Evaluation:
    async def evaluate(request: WritingRequest, draft: str) -> Evaluated:
        criteria = request.criteria or (
            Criterion(id="brief", instruction="Satisfy all material requirements."),
        )
        assessment, metric = await instruction.assess(request.prompt, draft, criteria)
        return Evaluated(assessment, (metric,))

    return evaluate


def rolling(
    tail_chars: int, max_prompt_bytes: int, budget: TokenBudget | None = None
) -> Continuation:
    def next_prompt(compiled: str, progress: Progress) -> str | None:
        if progress.finish != "length" or not progress.draft:
            return None
        available = max_prompt_bytes - len(compiled.encode())
        if available <= 0:
            return None
        suffix = progress.draft[-tail_chars:].encode()[-available:].decode(errors="ignore")
        if not suffix:
            return None
        if budget is None:
            return compiled + suffix
        limit = budget.prompt_limit(progress.next_tokens)
        if budget.count(compiled + suffix) <= limit:
            return compiled + suffix
        if budget.count(compiled) >= limit:
            return None
        # Count the joined prompt because tokenization can change at the join.
        lo, hi = 0, len(suffix)
        while lo + 1 < hi:
            mid = (lo + hi) // 2
            if budget.count(compiled + suffix[-mid:]) <= limit:
                lo = mid
            else:
                hi = mid
        return compiled + suffix[-lo:] if lo else None

    return next_prompt


async def basic_evaluation(_request: WritingRequest, draft: str) -> dict[str, float]:
    return {"words": float(len(draft.split()))}


def identity(draft: str) -> str:
    return draft


def measured_sum(values: Iterable[int | float | None]) -> float | None:
    items = list(values)
    if any(value is None for value in items):
        return None
    return sum(value for value in items if value is not None)


@dataclass(frozen=True)
class Pipeline:
    config: PipelineConfig
    compile: Compiler
    generate: Generator
    continue_from: Continuation
    assemble: Assembly
    evaluate: Evaluation
    continue_generate: Generator | None = None
    generation_budget: TokenBudget | None = None
    continuation_budget: TokenBudget | None = None
    edit: Editor | None = None

    async def run(self, request: WritingRequest) -> AsyncGenerator[Event, None]:
        config = self.config
        started = perf_counter()
        yield Started(
            model=config.provider.model,
            disclosure=DISCLOSURE if request.target is None else "AI-assisted revision",
        )

        stage_start = perf_counter()
        document = prepare_document(request)
        compiled_request = (
            request
            if document.brief == request.prompt
            else request.model_copy(update={"prompt": document.brief})
        )
        result = await self.compile(compiled_request)
        compiled = result if isinstance(result, Compiled) else Compiled(result)
        if not compiled.prefix.strip():
            raise ValueError("The compiled prompt is empty.")
        stages = [
            StageMetrics(
                stage="compile",
                elapsed_ms=(perf_counter() - stage_start) * 1000,
                inference=compiled.inference,
            )
        ]
        sampling = config.sampling
        output_limit = request.max_output_tokens or sampling.max_tokens
        if output_limit > sampling.max_tokens:
            raise ValueError(f"This profile allows up to {sampling.max_tokens:,} output tokens.")
        uses_rolling = "continue" in config.stages
        max_per_call = sampling.chunk_tokens if uses_rolling else output_limit
        text_parts: list[str] = []
        first_text_ms = None
        opening_tokens = None
        if document.target is None and compiled.opening and self.generation_budget is not None:
            opening_tokens = self.generation_budget.count(compiled.opening)
        draft_budget = output_limit - (opening_tokens or 0)
        if draft_budget <= 0:
            raise ValueError("The compiled opening exhausts the draft token budget.")
        requested_tokens = calls = 0
        finish = None
        next_prompt: str | None = compiled.prefix
        generation_started = perf_counter()
        continuations: list[CallMetrics] = []
        continuation_started = generation_started
        rolling_omitted_chars = 0

        while next_prompt is not None and requested_tokens < draft_budget:
            if len(next_prompt.encode()) > config.max_prompt_bytes:
                raise ValueError("The prompt exceeds this pipeline's byte limit.")
            budget = min(max_per_call, draft_budget - requested_tokens)
            seed = None if sampling.seed is None else (sampling.seed + calls) % (2**31)
            completion = CompletionRequest(
                next_prompt, budget, seed, sampling, config.prompt.system
            )
            stage: Stage = "generate" if calls == 0 else "continue"
            call = (
                InferenceCall(config.provider, self.generate, self.generation_budget)
                if stage == "generate"
                else InferenceCall(
                    config.continuation_provider or config.provider,
                    self.continue_generate or self.generate,
                    self.continuation_budget,
                )
            )
            calls += 1
            requested_tokens += budget
            part_start = len(text_parts)
            async with aclosing(call.stream(completion, stage)) as stream:
                async for part in stream:
                    if first_text_ms is None:
                        first_text_ms = (perf_counter() - started) * 1000
                        if document.target is None and compiled.opening:
                            yield Text(text=compiled.opening)
                    text_parts.append(part)
                    if document.target is None:
                        yield Text(text=part)

            metric = call.metrics
            assert metric is not None
            finish = metric.finish
            if stage == "generate":
                stages.append(
                    StageMetrics(
                        stage=stage,
                        elapsed_ms=(perf_counter() - generation_started) * 1000,
                        inference=(metric,),
                    )
                )
                continuation_started = perf_counter()
            else:
                continuations.append(metric)
            if (
                not uses_rolling
                or requested_tokens == draft_budget
                or len(text_parts) == part_start
            ):
                break
            progress = Progress(
                "".join(text_parts),
                calls,
                requested_tokens,
                finish,
                min(max_per_call, draft_budget - requested_tokens),
            )
            next_prompt = self.continue_from(compiled.prefix, progress)
            if next_prompt is not None and next_prompt.startswith(compiled.prefix):
                retained = next_prompt.removeprefix(compiled.prefix)
                if progress.draft.endswith(retained):
                    rolling_omitted_chars = max(
                        rolling_omitted_chars, len(progress.draft) - len(retained)
                    )

        generation_ms = (perf_counter() - generation_started) * 1000
        if uses_rolling:
            stages.append(
                StageMetrics(
                    stage="continue",
                    elapsed_ms=(perf_counter() - continuation_started) * 1000,
                    inference=tuple(continuations),
                )
            )
        draft = "".join(text_parts)
        if not draft.strip():
            raise ValueError("The model returned no text.")
        if document.target is None:
            draft = compiled.opening + draft
        elif finish != "stop":
            raise ValueError(
                "The replacement did not finish. The source is intact. "
                "Raise the output limit or choose a shorter excerpt."
            )
        evaluation = None
        for stage in config.stages[3 if uses_rolling else 2 :]:
            stage_start = perf_counter()
            inference: tuple[CallMetrics, ...] = ()
            if stage == "assemble":
                if document.target is not None:
                    assert request.source is not None
                    draft = document.replace(request.source, draft)
                else:
                    if self.edit is not None:
                        assembled, metric = await self.edit(compiled_request, draft)
                        inference = (metric,)
                    else:
                        assembled = self.assemble(draft)
                    if assembled != draft:
                        yield Assembled(text=assembled)
                    draft = assembled
            elif stage == "evaluate":
                evaluated = await self.evaluate(compiled_request, draft)
                if isinstance(evaluated, Evaluated):
                    evaluation = evaluated.assessment
                    inference = evaluated.inference
                else:
                    evaluation = evaluated
            stages.append(
                StageMetrics(
                    stage=stage,
                    elapsed_ms=(perf_counter() - stage_start) * 1000,
                    inference=inference,
                )
            )

        inference_metrics = [call for stage_metrics in stages for call in stage_metrics.inference]
        input_tokens = measured_sum(call.input_tokens for call in inference_metrics)
        output_tokens = measured_sum(call.output_tokens for call in inference_metrics)
        if document.target is not None:
            first_text_ms = (perf_counter() - started) * 1000
            yield Assembled(text=draft)
        yield Completed(
            metrics=Metrics(
                calls=len(inference_metrics),
                input_tokens=int(input_tokens) if input_tokens is not None else None,
                output_tokens=int(output_tokens) if output_tokens is not None else None,
                first_text_ms=first_text_ms,
                generation_ms=generation_ms,
                total_ms=(perf_counter() - started) * 1000,
                estimated_usd=measured_sum(call.estimated_usd for call in inference_metrics),
                finish=finish,
                stages=tuple(stages),
                opening_words=len(compiled.opening.split()) if document.target is None else 0,
                opening_tokens=opening_tokens,
                rolling_omitted_chars=rolling_omitted_chars,
            ),
            evaluation=evaluation,
            document_context=compiled.document_context,
            briefing=compiled.briefing,
            source_use=document.source_use,
        )


@dataclass(frozen=True)
class PipelineInference:
    continue_generate: Generator | None = None
    compiler: Instruction | None = None
    assembler: Instruction | None = None
    evaluator: Instruction | None = None


def build_pipeline(
    config: PipelineConfig, generate: Generator, inference: PipelineInference | None = None
) -> Pipeline:
    bindings = inference or PipelineInference()
    if any(
        setting is not None and binding is None
        for setting, binding in (
            (config.compiler, bindings.compiler),
            (config.continuation_provider, bindings.continue_generate),
            (config.assembler, bindings.assembler),
            (config.evaluator, bindings.evaluator),
        )
    ):
        raise ValueError("Bind every configured inference stage or use open_pipeline.")
    generation_budget = load_budget(config.provider)
    continuation_budget = (
        load_budget(config.continuation_provider)
        if config.continuation_provider
        else generation_budget
    )
    compiler = compile_with(config.prompt)
    if bindings.compiler is not None:
        if config.provider.mode == "chat":
            compiler = brief_with_instruction(
                config.prompt, bindings.compiler, config.compiler_system or BRIEFING_SYSTEM
            )
        else:
            compiler = compile_with_instruction(
                bindings.compiler, config.compiler_system or COMPILER_SYSTEM
            )
    edit = None
    if bindings.assembler is not None:
        if config.assembler_format == "patches":
            edit = patch_with_instruction(
                bindings.assembler, config.assembler_system or PATCH_SYSTEM
            )
        else:
            edit = edit_with_instruction(
                bindings.assembler, config.assembler_system or ASSEMBLY_SYSTEM
            )
    return Pipeline(
        config=config,
        compile=compiler,
        generate=generate,
        continue_from=rolling(config.tail_chars, config.max_prompt_bytes, continuation_budget),
        assemble=str.strip if config.assembly == "strip" else identity,
        evaluate=evaluate_with_instruction(bindings.evaluator)
        if bindings.evaluator
        else basic_evaluation,
        continue_generate=bindings.continue_generate,
        generation_budget=generation_budget,
        continuation_budget=continuation_budget,
        edit=edit,
    )


@asynccontextmanager
async def open_pipeline(config: PipelineConfig) -> AsyncGenerator[Pipeline, None]:
    async with AsyncExitStack() as stack:
        generators: dict[Provider, Generator] = {}

        async def bind(provider: Provider) -> Generator:
            if provider not in generators:
                client = await stack.enter_async_context(open_client(provider))
                generators[provider] = openai_generator(client, provider)
            return generators[provider]

        async def instruction(stage: InstructionStage | None) -> Instruction | None:
            if stage is None:
                return None
            return Instruction(stage, await bind(stage.provider), load_budget(stage.provider))

        continuation = config.continuation_provider
        yield build_pipeline(
            config,
            await bind(config.provider),
            PipelineInference(
                continue_generate=await bind(continuation) if continuation else None,
                compiler=await instruction(config.compiler),
                assembler=await instruction(config.assembler),
                evaluator=await instruction(config.evaluator),
            ),
        )
