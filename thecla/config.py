import os
import tomllib
from pathlib import Path
from string import Template
from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, HttpUrl, model_validator

Stage = Literal["compile", "generate", "continue", "assemble", "evaluate"]
DEFAULT_STAGES: tuple[Stage, ...] = ("compile", "generate", "assemble", "evaluate")

DOCUMENT_TEMPLATE = """Editorial assignment

$brief

Manuscript

$opening"""


class Settings(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)


class Context(Settings):
    tokenizer_file: str = Field(min_length=1)
    window_tokens: int = Field(gt=0)
    reserved_tokens: int = Field(default=0, ge=0)

    @model_validator(mode="after")
    def valid_reserve(self) -> Self:
        if self.reserved_tokens >= self.window_tokens:
            raise ValueError("Context reserve must be smaller than the context window.")
        return self


class Provider(Settings):
    mode: Literal["completion", "chat"] = "completion"
    base_url: HttpUrl = HttpUrl("http://127.0.0.1:8080/v1")
    model: str = Field(default="local-base", min_length=1)
    revision: str | None = None
    api_key_env: str | None = None
    stream_usage: bool = True
    cache_prompt: bool | None = None
    timeout_s: float = Field(default=180, gt=0)
    input_usd_per_million: float | None = Field(default=None, ge=0)
    output_usd_per_million: float | None = Field(default=None, ge=0)
    context: Context | None = None

    def api_key(self) -> str:
        if self.api_key_env is None:
            return "local"
        if key := os.environ.get(self.api_key_env):
            return key
        raise ValueError(f"Set {self.api_key_env} before using this provider.")


class Prompt(Settings):
    template: str = DOCUMENT_TEMPLATE
    opening: str = ""
    example: str = ""
    system: str | None = Field(default=None, min_length=1)

    @model_validator(mode="after")
    def valid_template(self) -> Self:
        template = Template(self.template)
        if not template.is_valid() or not set(template.get_identifiers()) <= {
            "brief",
            "opening",
            "example",
        }:
            raise ValueError(
                "Template supports only $brief, $opening and $example. Escape $ as $$."
            )
        if "brief" not in template.get_identifiers():
            raise ValueError("Template must include $brief.")
        return self


class Sampling(Settings):
    max_tokens: int = Field(default=1200, ge=1, le=32768)
    chunk_tokens: int = Field(default=400, ge=1, le=32768)
    temperature: float = Field(default=0.8, ge=0, le=2)
    top_p: float = Field(default=0.95, gt=0, le=1)
    seed: int | None = Field(default=None, ge=0, le=2**31 - 1)
    stop: tuple[str, ...] = Field(default=(), max_length=4)

    @model_validator(mode="after")
    def nonempty_stops(self) -> Self:
        if any(not value for value in self.stop):
            raise ValueError("Stop sequences must be nonempty.")
        return self


class InstructionStage(Settings):
    provider: Provider
    sampling: Sampling = Field(default_factory=lambda: Sampling(max_tokens=768, temperature=0))
    json_mode: bool | Literal["schema"] = True

    @model_validator(mode="after")
    def requires_chat(self) -> Self:
        if self.provider.mode != "chat":
            raise ValueError("Instruction stages require a chat provider.")
        return self


class PipelineConfig(Settings):
    name: str = Field(default="single", min_length=1)
    stages: tuple[Stage, ...] = DEFAULT_STAGES
    provider: Provider = Field(default_factory=Provider)
    prompt: Prompt = Field(default_factory=Prompt)
    sampling: Sampling = Field(default_factory=Sampling)
    compiler: InstructionStage | None = None
    compiler_system: str | None = Field(default=None, min_length=1)
    continuation_provider: Provider | None = None
    assembler: InstructionStage | None = None
    assembler_system: str | None = Field(default=None, min_length=1)
    assembler_format: Literal["draft", "patches"] = "draft"
    evaluator: InstructionStage | None = None
    tail_chars: int = Field(default=3000, ge=1, le=100000)
    assembly: Literal["verbatim", "strip"] = "verbatim"
    max_prompt_bytes: int = Field(default=16000, ge=1)

    @model_validator(mode="after")
    def valid_order(self) -> Self:
        if self.stages[:2] != ("compile", "generate"):
            raise ValueError("Stages must begin with compile, generate.")
        if len(set(self.stages)) != len(self.stages) or "assemble" not in self.stages:
            raise ValueError("Stages must be unique and include assemble.")
        if "continue" in self.stages:
            continuation = self.continuation_provider or self.provider
            if self.stages[2] != "continue" or any(
                provider.mode != "completion" for provider in (self.provider, continuation)
            ):
                raise ValueError("Continue requires native completion and must follow generate.")
        if self.compiler_system is not None and self.compiler is None:
            raise ValueError("A compiler system message requires an instruction compiler.")
        if self.prompt.system is not None and self.provider.mode != "chat":
            raise ValueError("A system prompt requires a chat writer.")
        if self.continuation_provider is not None and "continue" not in self.stages:
            raise ValueError("A continuation provider requires the continue stage.")
        if self.assembler_system is not None and self.assembler is None:
            raise ValueError("An assembly system message requires an instruction assembler.")
        if self.assembler_format == "patches" and self.assembler is None:
            raise ValueError("Patch assembly requires an instruction assembler.")
        if self.evaluator is not None and "evaluate" not in self.stages:
            raise ValueError("An evaluator requires the evaluate stage.")
        return self


def load_config(path: Path) -> PipelineConfig:
    with path.open("rb") as file:
        return PipelineConfig.model_validate(tomllib.load(file))
