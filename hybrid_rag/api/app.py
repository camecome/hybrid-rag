import sqlite3
import sys
from collections.abc import AsyncIterator
from contextlib import ExitStack, asynccontextmanager
from functools import partial
from time import perf_counter
from typing import Annotated
from uuid import UUID

import fire
import httpx
import structlog
import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.middleware.base import RequestResponseEndpoint
from starlette.responses import Response
from tokenizers import Tokenizer

from hybrid_rag.api.schemas import (
    DocumentHash,
    EvaluationIndex,
    QuestionRequest,
    SourceResponse,
    Version,
)
from hybrid_rag.errors import (
    ContextBudgetError,
    EmbeddingInputError,
    EmbeddingServiceError,
    IndexConsistencyError,
    IndexNotReadyError,
    LLMServiceError,
    QueryTooLongError,
    VectorStoreError,
)
from hybrid_rag.evaluation.archive import save_archive
from hybrid_rag.evaluation.provenance import code_version
from hybrid_rag.index.embeddings import EmbeddingClient
from hybrid_rag.index.retrieval import Retriever
from hybrid_rag.index.vector_store import VectorStore
from hybrid_rag.index.versions import CorpusVersions
from hybrid_rag.ingest.uploads import prepare_uploads
from hybrid_rag.jobs.worker import worker_running
from hybrid_rag.logging_config import configure_logging
from hybrid_rag.models import RagAnswer, SearchResult
from hybrid_rag.rag.context import ContextBuilder
from hybrid_rag.rag.llm import QwenClient
from hybrid_rag.rag.pipeline import RagService
from hybrid_rag.settings import Settings
from hybrid_rag.storage.database import Database
from hybrid_rag.storage.files import save_upload, validate_document_name
from hybrid_rag.storage.models import EvaluationOptions, IndexTask

logger = structlog.get_logger(__name__)


def create_app(settings: Settings | None = None, rag: RagService | None = None) -> FastAPI:
    settings = settings or Settings.from_env()
    database = Database(settings.data_dir / "state.sqlite3")

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        nonlocal rag
        with ExitStack() as stack:
            if rag is None:
                store = VectorStore(settings.index)
                stack.callback(store.close)
                embeddings = EmbeddingClient(settings.embeddings)
                stack.callback(embeddings.close)
                llm = QwenClient(settings.qwen)
                stack.callback(llm.close)
                rag = RagService(
                    Retriever(embeddings, CorpusVersions(store)),
                    ContextBuilder(
                        Tokenizer.from_pretrained(settings.qwen.tokenizer_name), settings.qwen
                    ),
                    llm,
                )
            yield

    app = FastAPI(title="hybrid-rag", lifespan=lifespan)

    @app.middleware("http")
    async def log_request(request: Request, call_next: RequestResponseEndpoint) -> Response:
        started, status = perf_counter(), 500
        try:
            response = await call_next(request)
            status = response.status_code
            return response
        finally:
            logger.info(
                "api_request",
                method=request.method,
                endpoint=request.url.path,
                status=status,
                duration_ms=round((perf_counter() - started) * 1000, 2),
            )

    @app.exception_handler(RequestValidationError)
    async def validation_error(request: Request, error: RequestValidationError) -> JSONResponse:
        message = "; ".join(item["msg"] for item in error.errors())
        return JSONResponse(
            status_code=422, content={"detail": {"code": "invalid_input", "message": message}}
        )

    async def application_error(request: Request, error: Exception) -> JSONResponse:
        status, code = 503, "service_unavailable"
        if isinstance(error, IndexNotReadyError):
            status, code = 409, "index_not_ready"
        elif isinstance(
            error, (ValueError, ContextBudgetError, QueryTooLongError, EmbeddingInputError)
        ):
            status, code = 422, "invalid_input"
        if status >= 500:
            logger.error("api_failed", endpoint=request.url.path, error=str(error))
        return JSONResponse(
            status_code=status, content={"detail": {"code": code, "message": str(error)}}
        )

    for error_type in (
        ValueError,
        IndexNotReadyError,
        IndexConsistencyError,
        EmbeddingServiceError,
        VectorStoreError,
        LLMServiceError,
        OSError,
        sqlite3.Error,
        httpx.HTTPError,
    ):
        app.add_exception_handler(error_type, application_error)

    def service() -> RagService:
        if rag is None:
            raise HTTPException(503, "The application is starting.")
        return rag

    def check_version(version: str | None) -> None:
        if version is None:
            return
        store = service().retriever.versions.store
        if not database.was_published(version):
            try:
                active = store.current_version()
            except IndexNotReadyError:
                active = None
            if active != version:
                raise HTTPException(404, "Published corpus version not found.")
        if not store.has_version(version):
            raise HTTPException(404, "Corpus version not found.")

    @app.get("/health")
    def health() -> dict[str, object]:
        return {"status": "ok", "worker_running": worker_running(settings.data_dir)}

    @app.get("/ready")
    def ready() -> dict[str, str]:
        try:
            service().retriever.versions.store.current_version()
        except IndexNotReadyError:
            pass
        service().llm.validate_model()
        with httpx.Client(timeout=5) as http:
            response = http.get(settings.embeddings.base_url.removesuffix("/v1") + "/health")
            response.raise_for_status()
        if not worker_running(settings.data_dir):
            raise HTTPException(503, "The indexing worker is not running.")
        return {"status": "ready"}

    @app.post(
        "/index",
        status_code=202,
        response_model=IndexTask,
        # FastAPI requires an integer here; avoid its default 1000-file cap.
        form_limits={"max_files": sys.maxsize},
    )
    def index_documents(files: Annotated[list[UploadFile], File()]) -> IndexTask:
        try:
            if settings.max_upload_files and len(files) > settings.max_upload_files:
                raise ValueError(f"Upload at most {settings.max_upload_files} files per task.")
            names = [upload.filename or "" for upload in files]
            for name in names:
                validate_document_name(name)
            if len(set(names)) != len(names):
                raise ValueError(
                    "Document paths within one upload must be distinct. "
                    "Use folder upload to preserve paths for files with the same name."
                )
            uploads = [(name, upload.file) for name, upload in zip(names, files, strict=True)]
            documents = [
                save_upload(
                    settings.data_dir,
                    name,
                    iter(partial(stream.read, 1024 * 1024), b""),
                    settings.max_upload_bytes,
                )
                for name, stream in prepare_uploads(uploads, settings.max_upload_bytes)
            ]
            if not documents:
                raise ValueError("No indexable documents remain after removing utility pages.")
            task = database.enqueue(documents)
            logger.info(
                "index_task_queued",
                task_id=task.id,
                file_count=len(documents),
                skipped_files=len(files) - len(documents),
            )
            return task
        finally:
            for upload in files:
                upload.file.close()

    @app.get("/index/tasks", response_model=list[IndexTask])
    def tasks(
        limit: Annotated[int, Query(ge=1, le=100)] = 50, offset: Annotated[int, Query(ge=0)] = 0
    ) -> list[IndexTask]:
        return database.list_tasks(limit, offset)

    @app.post("/evaluation/index", status_code=202, response_model=IndexTask)
    def index_evaluation(
        archive: Annotated[UploadFile, File()],
        chunk_tokens: Annotated[int, Form(ge=16, le=512)],
        overlap_tokens: Annotated[int, Form(ge=0)],
    ) -> IndexTask:
        try:
            options = EvaluationOptions(chunk_tokens=chunk_tokens, overlap_tokens=overlap_tokens)
            documents = save_archive(archive.file, settings)
            task = database.enqueue(documents, evaluation=options)
            logger.info("evaluation_index_queued", task_id=task.id, file_count=len(documents))
            return task
        finally:
            archive.file.close()

    @app.get("/evaluation/index/{version}", response_model=EvaluationIndex)
    def evaluation_index(version: Version) -> EvaluationIndex:
        check_version(version)
        try:
            task = database.published_task(version)
        except KeyError as error:
            raise HTTPException(404, "Evaluation index not found.") from error
        if task.evaluation is None:
            raise HTTPException(404, "This version is not an evaluation index.")
        retriever = service().retriever
        return EvaluationIndex(
            corpus=retriever.versions.load(version).data.info,
            chunking=task.evaluation,
            retrieval=retriever.config,
            documents=[
                DocumentHash(name=document.name, sha256=document.sha256)
                for document in database.documents(version)
            ],
            code=code_version(),
            build=database.build(version),
        )

    @app.get("/index/status/{task_id}", response_model=IndexTask)
    def task_status(task_id: str) -> IndexTask:
        try:
            return database.get_task(task_id)
        except KeyError as error:
            raise HTTPException(404, "Indexing task not found.") from error

    @app.post("/ask", response_model=RagAnswer)
    def ask(body: QuestionRequest) -> RagAnswer:
        check_version(body.version)
        return service().ask(body.query, body.mode, body.version)

    @app.post("/search", response_model=SearchResult)
    def search(body: QuestionRequest) -> SearchResult:
        check_version(body.version)
        return service().retriever.retrieve(body.query, body.mode, body.version)

    @app.get("/sources/{source_id}", response_model=SourceResponse)
    def source(source_id: UUID, version: Annotated[Version, Query()]) -> SourceResponse:
        check_version(version)
        chunk = service().retriever.versions.store.get_chunk(version, str(source_id))
        if chunk is None:
            raise HTTPException(404, "Source not found in this corpus version.")
        return SourceResponse(source_id=str(source_id), corpus_version=version, chunk=chunk)

    return app


def serve(host: str = "127.0.0.1", port: int = 8000) -> None:
    """Start the document API; indexing runs in rag-worker."""
    configure_logging()
    uvicorn.run(create_app(), host=host, port=port, log_config=None, access_log=False)


def main() -> None:
    fire.Fire(serve)
