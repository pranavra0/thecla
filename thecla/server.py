import logging
import os
from collections.abc import AsyncGenerator, AsyncIterator
from contextlib import aclosing, asynccontextmanager
from pathlib import Path
from typing import Annotated

from fastapi import Depends, FastAPI, Request
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles
from openai import APIError

from .config import load_config
from .document import WritingRequest
from .pipeline import Failed, Pipeline, open_pipeline

logger = logging.getLogger(__name__)
ROOT = Path(__file__).resolve().parents[1]


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    path = Path(os.environ.get("THECLA_CONFIG", ROOT / "configs" / "prose.toml"))
    config = load_config(path)
    async with open_pipeline(config) as pipeline:
        app.state.pipeline = pipeline
        yield


app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)


def get_pipeline(request: Request) -> Pipeline:
    return request.app.state.pipeline


@app.post("/api/generate")
async def generate(
    body: WritingRequest,
    pipeline: Annotated[Pipeline, Depends(get_pipeline)],
) -> StreamingResponse:
    async def events() -> AsyncIterator[str]:
        async with aclosing(pipeline.run(body)) as stream:
            try:
                async for event in stream:
                    yield event.model_dump_json() + "\n"
            except APIError as error:
                logger.warning("Inference provider failed: %s", type(error).__name__)
                status = getattr(error, "status_code", None)
                detail = f" (HTTP {status})" if isinstance(status, int) else ""
                yield (
                    Failed(
                        message=f"Inference provider request failed{detail}. "
                        "Check the local server and submit again."
                    ).model_dump_json()
                    + "\n"
                )
            except ValueError as error:
                yield Failed(message=str(error)).model_dump_json() + "\n"

    return StreamingResponse(
        events(),
        media_type="application/x-ndjson",
        headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"},
    )


dist = ROOT / "frontend" / "dist"
if dist.is_dir():
    app.mount("/", StaticFiles(directory=dist, html=True))
