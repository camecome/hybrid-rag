import base64
import struct
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import replace
from time import perf_counter
from typing import Literal

import fire
import structlog
import uvicorn
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, StrictInt, StrictStr
from starlette.middleware.base import RequestResponseEndpoint
from starlette.responses import Response

from hybrid_rag.config import E5ServerConfig
from hybrid_rag.errors import EmbeddingInputError
from hybrid_rag.inference.e5 import E5Encoder
from hybrid_rag.logging_config import configure_logging

logger = structlog.get_logger(__name__)


class EmbeddingRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    model: StrictStr
    input: StrictStr | list[StrictStr]
    encoding_format: Literal["float", "base64"] = "float"
    dimensions: StrictInt | None = None
    user: StrictStr | None = None


def error_response(status: int, message: str, code: str, param: str | None = None) -> JSONResponse:
    return JSONResponse(
        status_code=status,
        content={
            "error": {
                "message": message,
                "type": "invalid_request_error" if status < 500 else "server_error",
                "param": param,
                "code": code,
            }
        },
    )


def create_app(config: E5ServerConfig | None = None) -> FastAPI:
    config = config or E5ServerConfig()
    encoder: E5Encoder | None = None

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        nonlocal encoder
        try:
            encoder = E5Encoder.load(config)
        except (OSError, RuntimeError, ValueError):
            logger.exception("e5_loading_failed", model=config.model)
            raise
        try:
            yield
        finally:
            encoder = None
            logger.info("e5_stopped")

    app = FastAPI(title="hybrid-rag E5 server", lifespan=lifespan)

    @app.middleware("http")
    async def log_request(request: Request, call_next: RequestResponseEndpoint) -> Response:
        started = perf_counter()
        status = 500
        try:
            response = await call_next(request)
            status = response.status_code
            return response
        finally:
            logger.info(
                "embedding_http_request",
                method=request.method,
                endpoint=request.url.path,
                status=status,
                duration_ms=round((perf_counter() - started) * 1000, 2),
            )

    @app.exception_handler(RequestValidationError)
    async def invalid_request(request: Request, error: RequestValidationError) -> JSONResponse:
        problems = "; ".join(
            f"{'.'.join(map(str, item['loc']))}: {item['msg']}" for item in error.errors()
        )
        return error_response(400, problems, "invalid_request")

    @app.get("/health")
    def health() -> JSONResponse:
        if encoder is None:
            return error_response(503, "The E5 model is not ready yet.", "model_not_ready")
        return JSONResponse(
            {
                "status": "ok",
                "model": config.model,
                "dimensions": config.dimensions,
                "max_tokens": config.max_tokens,
                "device": config.device,
            }
        )

    @app.get("/v1/models")
    def models() -> dict[str, object]:
        return {
            "object": "list",
            "data": [{"id": config.model, "object": "model", "created": 0, "owned_by": "local"}],
        }

    @app.post("/v1/embeddings")
    def embeddings(body: EmbeddingRequest) -> JSONResponse:
        if body.model != config.model:
            return error_response(
                404,
                "The requested model is not served by this server.",
                "model_not_found",
                "model",
            )
        if body.dimensions is not None and body.dimensions != config.dimensions:
            return error_response(
                400,
                "E5 supports only 384-dimensional embeddings.",
                "unsupported_dimensions",
                "dimensions",
            )
        if encoder is None:
            return error_response(503, "The E5 model is not ready yet.", "model_not_ready")
        texts = [body.input] if isinstance(body.input, str) else body.input
        try:
            vectors, tokens = encoder.encode(texts)
        except EmbeddingInputError as error:
            return error_response(400, str(error), error.code, "input")
        except (RuntimeError, OSError):
            logger.exception("e5_inference_failed", input_count=len(texts))
            return error_response(503, "Could not compute E5 embeddings.", "inference_failed")
        data = []
        for index, vector in enumerate(vectors):
            embedding: list[float] | str = vector
            if body.encoding_format == "base64":
                embedding = base64.b64encode(struct.pack(f"<{len(vector)}f", *vector)).decode(
                    "ascii"
                )
            data.append({"object": "embedding", "index": index, "embedding": embedding})
        return JSONResponse(
            {
                "object": "list",
                "model": config.model,
                "data": data,
                "usage": {"prompt_tokens": tokens, "total_tokens": tokens},
            }
        )

    return app


def serve(host: str | None = None, port: int | None = None, device: str | None = None) -> None:
    """Start the E5 HTTP server and load its weights once at startup."""
    config = E5ServerConfig()
    config = replace(
        config,
        host=host if host is not None else config.host,
        port=port if port is not None else config.port,
        device=device if device is not None else config.device,
    )
    configure_logging()
    uvicorn.run(
        create_app(config), host=config.host, port=config.port, log_config=None, access_log=False
    )


def main() -> None:
    fire.Fire(serve)
