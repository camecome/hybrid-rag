import os
import time
from collections.abc import Callable, Sequence
from contextlib import ExitStack
from pathlib import Path
from types import TracebackType
from typing import BinaryIO, Self, TypeVar

import httpx
import structlog
from pydantic import BaseModel, TypeAdapter, ValidationError

from hybrid_rag.api.schemas import EvaluationIndex, SourceResponse
from hybrid_rag.index.retrieval import SearchMode
from hybrid_rag.models import RagAnswer, SearchResult
from hybrid_rag.storage.models import EvaluationOptions, IndexTask

logger = structlog.get_logger(__name__)
T = TypeVar("T")


class ApiError(RuntimeError):
    def __init__(self, message: str, code: str = "request_failed", status: int | None = None):
        super().__init__(message)
        self.code = code
        self.status = status


class _ErrorDetail(BaseModel):
    message: str
    code: str = "request_failed"


class _ErrorResponse(BaseModel):
    detail: _ErrorDetail | str


class ApiClient:
    def __init__(
        self, base_url: str | None = None, http_client: httpx.Client | None = None
    ) -> None:
        self.base_url = (
            base_url or os.environ.get("RAG_API_URL") or "http://localhost:8000"
        ).rstrip("/")
        if not self.base_url.startswith(("http://", "https://")):
            raise ValueError("RAG_API_URL must be an HTTP URL.")
        self._owns_client = http_client is None
        self._http = http_client or httpx.Client(timeout=httpx.Timeout(90, connect=5))

    def close(self) -> None:
        if self._owns_client:
            self._http.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        error_type: type[BaseException] | None,
        error: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()

    def _send(self, request: httpx.Request, adapter: TypeAdapter[T]) -> T:
        try:
            response = self._http.send(request)
        except httpx.HTTPError as error:
            logger.error("api_connection_failed", error=str(error))
            raise ApiError(f"Cannot reach the RAG API: {error}", "connection_error") from error
        if response.is_error:
            code, message = "request_failed", response.reason_phrase
            try:
                detail = _ErrorResponse.model_validate_json(response.content).detail
                if isinstance(detail, str):
                    message = detail
                else:
                    code, message = detail.code, detail.message
            except ValidationError:
                pass
            logger.warning("api_request_rejected", status=response.status_code, code=code)
            raise ApiError(message, code, response.status_code)
        try:
            return adapter.validate_json(response.content)
        except ValidationError as error:
            raise ApiError(
                "The RAG API returned an invalid response.", "invalid_response"
            ) from error

    def upload(self, files: Sequence[tuple[str, BinaryIO]]) -> IndexTask:
        if not files:
            raise ValueError("Select at least one document.")
        request = self._http.build_request(
            "POST",
            f"{self.base_url}/index",
            files=[("files", (name, stream, "application/octet-stream")) for name, stream in files],
        )
        return self._send(request, TypeAdapter(IndexTask))

    def index(self, paths: Sequence[Path], root: Path | None = None) -> IndexTask:
        with ExitStack() as stack:
            files = [
                (
                    path.relative_to(root).as_posix() if root is not None else path.name,
                    stack.enter_context(path.open("rb")),
                )
                for path in paths
            ]
            return self.upload(files)

    def index_evaluation(self, archive: BinaryIO, options: EvaluationOptions) -> IndexTask:
        archive.seek(0)
        request = self._http.build_request(
            "POST",
            f"{self.base_url}/evaluation/index",
            data={key: str(value) for key, value in options.model_dump().items()},
            files={"archive": ("corpus.zip", archive, "application/zip")},
        )
        return self._send(request, TypeAdapter(IndexTask))

    def evaluation_index(self, version: str) -> EvaluationIndex:
        request = self._http.build_request("GET", f"{self.base_url}/evaluation/index/{version}")
        return self._send(request, TypeAdapter(EvaluationIndex))

    def status(self, task_id: str) -> IndexTask:
        request = self._http.build_request("GET", f"{self.base_url}/index/status/{task_id}")
        return self._send(request, TypeAdapter(IndexTask))

    def tasks(self, limit: int = 50, offset: int = 0) -> list[IndexTask]:
        request = self._http.build_request(
            "GET", f"{self.base_url}/index/tasks", params={"limit": limit, "offset": offset}
        )
        return self._send(request, TypeAdapter(list[IndexTask]))

    def wait(
        self,
        task_id: str,
        timeout: float = 900,
        poll_seconds: float = 1,
        on_progress: Callable[[IndexTask], None] | None = None,
    ) -> IndexTask:
        if timeout <= 0 or not 0 < poll_seconds <= 60:
            raise ValueError("Use a positive timeout and a polling interval of at most 60 seconds.")
        deadline = time.monotonic() + timeout
        previous: IndexTask | None = None
        while True:
            task = self.status(task_id)
            if on_progress is not None and task != previous:
                on_progress(task)
            previous = task
            if task.status == "succeeded":
                return task
            if task.status == "failed":
                raise ApiError(task.error or "Indexing failed.", "indexing_failed")
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise ApiError(
                    f"Task {task_id} is still {task.status}. Check its status later.",
                    "wait_timeout",
                )
            time.sleep(min(poll_seconds, remaining))

    def ask(self, query: str, mode: SearchMode = "hybrid", version: str | None = None) -> RagAnswer:
        request = self._http.build_request(
            "POST", f"{self.base_url}/ask", json={"query": query, "mode": mode, "version": version}
        )
        return self._send(request, TypeAdapter(RagAnswer))

    def search(
        self, query: str, mode: SearchMode = "hybrid", version: str | None = None
    ) -> SearchResult:
        request = self._http.build_request(
            "POST",
            f"{self.base_url}/search",
            json={"query": query, "mode": mode, "version": version},
        )
        return self._send(request, TypeAdapter(SearchResult))

    def source(self, source_id: str, version: str) -> SourceResponse:
        request = self._http.build_request(
            "GET", f"{self.base_url}/sources/{source_id}", params={"version": version}
        )
        return self._send(request, TypeAdapter(SourceResponse))
