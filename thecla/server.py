import logging
from collections.abc import AsyncGenerator, AsyncIterator
from contextlib import aclosing, asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Literal, Self, cast

import httpx
from fastapi import Depends, FastAPI, HTTPException, Request, Response
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import AnyHttpUrl, BaseModel, Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict
from starlette.middleware.trustedhost import TrustedHostMiddleware

from thecla.halo import BaseProvider, FrontierProvider, HaloError, RunRequest, run
from thecla.providers import (
    AuthStatus,
    CodexModel,
    CodexProvider,
    LoginChallenge,
    OpenAICompatibleProvider,
    ProviderError,
    VllmProvider,
)

logger = logging.getLogger(__name__)
FRONTEND_DIST = Path(__file__).resolve().parents[1] / "frontend" / "dist"
FrontierKind = Literal["codex", "openai-compatible"]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="THECLA_")

    base_url: AnyHttpUrl = AnyHttpUrl("http://127.0.0.1:8001/v1")
    base_model: str = "Qwen/Qwen3-8B-Base"
    base_api_key: SecretStr | None = None
    base_top_p: float = Field(default=0.95, gt=0, le=1)
    frontier_provider: FrontierKind = "codex"
    frontier_model: str | None = None
    frontier_token_budget: int = Field(default=16_384, ge=1024, le=128_000)
    frontier_url: AnyHttpUrl = AnyHttpUrl("https://api.openai.com/v1")
    frontier_api_key: SecretStr | None = None
    codex_bin: str = "codex"
    codex_effort: str | None = None
    codex_turn_timeout: float = Field(default=180, gt=0)
    codex_home: Path = Path("~/.local/share/thecla/codex")

    @model_validator(mode="after")
    def require_frontier_model(self) -> Self:
        if self.frontier_provider == "openai-compatible" and not self.frontier_model:
            raise ValueError("Set THECLA_FRONTIER_MODEL for the openai-compatible provider.")
        return self


class Status(BaseModel):
    base_model: str
    frontier_model: str | None
    frontier_provider: FrontierKind
    auth: AuthStatus


class StreamError(BaseModel):
    type: Literal["error"] = "error"
    message: str


class GenerateRequest(RunRequest):
    codex_model: str | None = Field(default=None, min_length=1)


@dataclass(frozen=True, slots=True)
class CodexFrontier:
    provider: CodexProvider
    model: str

    async def decide(self, prompt: str, output_schema: dict[str, object]) -> str:
        return await self.provider.decide(prompt, output_schema, model=self.model)


@dataclass(frozen=True, slots=True)
class Providers:
    base: BaseProvider
    frontier: FrontierProvider
    codex: CodexProvider | None = None


def get_providers(request: Request) -> Providers:
    return cast(Providers, request.state.providers)


def require_same_origin(request: Request) -> None:
    # Local CLI users can omit Origin. Browsers may only spend credits from the app origin.
    origin = request.headers.get("origin")
    if origin is not None and origin != f"{request.url.scheme}://{request.headers['host']}":
        raise HTTPException(403, "This endpoint only accepts same-origin browser requests.")


async def run_stream(
    payload: RunRequest, base: BaseProvider, frontier: FrontierProvider
) -> AsyncIterator[str]:
    try:
        async with aclosing(run(payload, base, frontier)) as events:
            async for event in events:
                yield event.model_dump_json() + "\n"
    except (HaloError, ProviderError) as exc:
        yield StreamError(message=str(exc)).model_dump_json() + "\n"
    except Exception:
        logger.exception("Run failed")
        yield StreamError(message="The run stopped unexpectedly.").model_dump_json() + "\n"


def create_app(settings: Settings | None = None) -> FastAPI:
    config = settings if settings is not None else Settings()

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncGenerator[dict[str, Providers], None]:
        async with httpx.AsyncClient(
            timeout=httpx.Timeout(240, connect=10), trust_env=False
        ) as client:
            base = VllmProvider(
                client,
                str(config.base_url),
                config.base_model,
                config.base_api_key.get_secret_value() if config.base_api_key else None,
                top_p=config.base_top_p,
            )
            if config.frontier_provider == "codex":
                codex = CodexProvider(
                    config.frontier_model,
                    config.codex_bin,
                    config.codex_home.expanduser().resolve(),
                    effort=config.codex_effort,
                    turn_timeout=config.codex_turn_timeout,
                )
                try:
                    yield {"providers": Providers(base, codex, codex)}
                finally:
                    await codex.aclose()
            else:
                assert config.frontier_model is not None
                frontier = OpenAICompatibleProvider(
                    client,
                    str(config.frontier_url),
                    config.frontier_model,
                    config.frontier_api_key.get_secret_value() if config.frontier_api_key else None,
                )
                yield {"providers": Providers(base, frontier)}

    app = FastAPI(title="Thecla", lifespan=lifespan)
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1"])

    @app.get("/api/status")
    async def status(
        response: Response, providers: Annotated[Providers, Depends(get_providers)]
    ) -> Status:
        response.headers["Cache-Control"] = "no-store"
        auth = (
            await providers.codex.auth_status()
            if providers.codex is not None
            else AuthStatus(state="not_required", message=None)
        )
        return Status(
            base_model=config.base_model,
            frontier_model=config.frontier_model,
            frontier_provider=config.frontier_provider,
            auth=auth,
        )

    @app.post("/api/auth/login", dependencies=[Depends(require_same_origin)])
    async def login(
        response: Response, providers: Annotated[Providers, Depends(get_providers)]
    ) -> LoginChallenge:
        response.headers["Cache-Control"] = "no-store"
        if providers.codex is None:
            raise HTTPException(409, "The configured provider does not use ChatGPT sign-in.")
        try:
            return await providers.codex.login()
        except ProviderError as exc:
            raise HTTPException(502, str(exc)) from exc

    @app.get("/api/codex/models")
    async def codex_models(
        response: Response, providers: Annotated[Providers, Depends(get_providers)]
    ) -> list[CodexModel]:
        response.headers["Cache-Control"] = "no-store"
        if providers.codex is None:
            raise HTTPException(404, "The configured provider does not use Codex.")
        auth = await providers.codex.auth_status()
        if auth.state != "signed_in":
            raise HTTPException(503, auth.message or "Sign in with ChatGPT first.")
        try:
            return await providers.codex.list_models()
        except ProviderError as exc:
            raise HTTPException(502, str(exc)) from exc

    @app.post("/api/run", dependencies=[Depends(require_same_origin)])
    async def generate(
        payload: GenerateRequest, providers: Annotated[Providers, Depends(get_providers)]
    ) -> StreamingResponse:
        frontier = providers.frontier
        codex = providers.codex
        if codex is not None:
            auth = await codex.auth_status()
            if auth.state != "signed_in":
                raise HTTPException(503, auth.message or "Sign in with ChatGPT first.")
        if payload.codex_model is not None:
            if codex is None:
                raise HTTPException(422, "Model selection is only available for Codex.")
            try:
                models = await codex.list_models()
            except ProviderError as exc:
                raise HTTPException(502, str(exc)) from exc
            if not any(model.id == payload.codex_model for model in models):
                raise HTTPException(422, "The selected Codex model is no longer available.")
            frontier = CodexFrontier(codex, payload.codex_model)
        token_budget = config.frontier_token_budget
        if "frontier_token_budget" in payload.model_fields_set:
            token_budget = min(payload.frontier_token_budget, token_budget)
        bounded = payload.model_copy(update={"frontier_token_budget": token_budget})
        return StreamingResponse(
            run_stream(bounded, providers.base, frontier),
            media_type="application/x-ndjson",
            headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"},
        )

    if FRONTEND_DIST.is_dir():
        app.mount("/", StaticFiles(directory=FRONTEND_DIST, html=True), name="frontend")
    return app


app = create_app()
