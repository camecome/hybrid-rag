from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

import httpx
import pytest
from fastapi.testclient import TestClient
from structlog.testing import capture_logs
from tokenizers import Tokenizer

from hybrid_rag.api.app import create_app
from hybrid_rag.config import ChunkingConfig
from hybrid_rag.errors import LLMServiceError, VectorStoreError
from hybrid_rag.index.indexing import Indexer
from hybrid_rag.jobs.indexing import IndexJobs
from hybrid_rag.models import Chunk
from hybrid_rag.rag.pipeline import RagService
from hybrid_rag.settings import Settings
from hybrid_rag.storage.database import Database


@pytest.fixture
def api(rag: RagService, tmp_path: Path) -> Iterator[TestClient]:
    settings = Settings(data_dir=tmp_path, max_upload_bytes=1000, chunking=ChunkingConfig(24, 3))
    with TestClient(create_app(settings, rag)) as client:
        yield client


def test_upload_returns_202_before_indexing_and_status_survives_restart(
    api: TestClient,
    indexer: Indexer,
    tokenizer: Tokenizer,
    rag: RagService,
    tmp_path: Path,
    embedding_requests: list[httpx.Request],
) -> None:
    response = api.post("/index", files=[("files", ("guide.md", b"word0 word1"))])
    assert response.status_code == 202
    task = response.json()
    assert task["status"] == "queued" and task["files"] == ["guide.md"]
    assert embedding_requests == []
    settings = Settings(data_dir=tmp_path, chunking=ChunkingConfig(24, 3))
    jobs = IndexJobs(settings, Database(tmp_path / "state.sqlite3"), indexer, tokenizer)
    assert jobs.run_once()
    status = api.get(f"/index/status/{task['id']}").json()
    assert status["status"] == "succeeded" and status["chunk_count"] == 1
    with TestClient(create_app(settings, rag)) as restarted:
        assert restarted.get("/index/tasks").json()[0] == status


def test_blank_queries_and_empty_index_do_not_call_models(
    api: TestClient, embedding_requests: list[httpx.Request], qwen_requests: list[httpx.Request]
) -> None:
    for path in ("/ask", "/search"):
        assert api.post(path, json={"query": " \n\t"}).status_code == 422
        response = api.post(path, json={"query": "question"})
        assert response.status_code == 409
        assert response.json()["detail"]["code"] == "index_not_ready"
    assert embedding_requests == qwen_requests == []


def test_answer_search_and_old_source_version(
    api: TestClient,
    indexer: Indexer,
    sample_chunks: list[Chunk],
    qwen_requests: list[httpx.Request],
) -> None:
    old = indexer.index_chunks(sample_chunks)
    result = api.post("/search", json={"query": "numpy", "mode": "hybrid"})
    assert result.status_code == 200 and not qwen_requests
    hit = result.json()["hits"][0]
    answer = api.post("/ask", json={"query": "numpy"})
    assert answer.status_code == 200 and answer.json()["citations"]["numbers"] == [1]
    indexer.index_chunks([replace(sample_chunks[0], text="new version")])
    source = api.get(f"/sources/{hit['source_id']}", params={"version": old.version})
    assert source.status_code == 200 and source.json()["chunk"]["source"] == "numpy.md"
    assert (
        api.post("/search", json={"query": "numpy", "version": old.version}).json()[
            "corpus_version"
        ]
        == old.version
    )
    assert api.get(f"/sources/{uuid4()}", params={"version": old.version}).status_code == 404
    assert (
        api.get(f"/sources/{hit['source_id']}", params={"version": uuid4().hex}).status_code == 404
    )
    assert api.get(f"/sources/{hit['source_id']}").status_code == 422


@pytest.mark.parametrize(
    "files",
    [
        [("files", ("empty.txt", b""))],
        [("files", ("../escape.txt", b"text"))],
        [("files", ("file.exe", b"text"))],
        [("files", ("big.txt", b"x" * 1001))],
        [("files", ("same.txt", b"a")), ("files", ("same.txt", b"b"))],
    ],
)
def test_upload_errors_create_no_job(
    api: TestClient, files: list[tuple[str, tuple[str, bytes]]]
) -> None:
    assert api.post("/index", files=files).status_code == 422
    assert api.get("/index/tasks").json() == []


def test_text_extraction_failure_is_visible_in_task(
    api: TestClient, indexer: Indexer, tokenizer: Tokenizer, tmp_path: Path
) -> None:
    response = api.post("/index", files=[("files", ("empty.md", b" \n"))])
    assert response.status_code == 202
    jobs = IndexJobs(
        Settings(data_dir=tmp_path), Database(tmp_path / "state.sqlite3"), indexer, tokenizer
    )
    jobs.run_once()
    status = api.get(f"/index/status/{response.json()['id']}").json()
    assert status["status"] == "failed" and status["error"]


@pytest.mark.parametrize("stage", ["qdrant", "llm"])
def test_service_errors_are_503_not_refusals(
    api: TestClient, indexer: Indexer, sample_chunks: list[Chunk], rag: RagService, stage: str
) -> None:
    indexer.index_chunks(sample_chunks)
    target = rag.retriever if stage == "qdrant" else rag.llm
    method = "retrieve" if stage == "qdrant" else "generate"
    error = (
        VectorStoreError("Qdrant offline")
        if stage == "qdrant"
        else LLMServiceError("Ollama offline")
    )
    with patch.object(target, method, side_effect=error), capture_logs() as logs:
        response = api.post("/ask", json={"query": "numpy"})
    assert response.status_code == 503
    assert response.json()["detail"]["code"] == "service_unavailable"
    assert logs[-1]["status"] == 503 and logs[-1]["endpoint"] == "/ask"


def test_unknown_task_and_invalid_requests(api: TestClient) -> None:
    assert api.get("/index/status/unknown").status_code == 404
    assert api.post("/ask", json={"query": "q", "mode": "invalid"}).status_code == 422
    assert api.post("/search", json={"query": "q", "version": "../escape"}).status_code == 422
    assert api.get("/index/tasks", params={"limit": 0}).status_code == 422
    assert api.get("/health").json() == {"status": "ok", "worker_running": False}
