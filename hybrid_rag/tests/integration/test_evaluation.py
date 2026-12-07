import csv
import json
import sqlite3
from pathlib import Path
from unittest.mock import patch

import httpx
import pytest
from tokenizers import Tokenizer

from hybrid_rag.cli.main import RagCLI
from hybrid_rag.client.api import ApiClient, ApiError
from hybrid_rag.config import ChunkingConfig, RetrievalConfig
from hybrid_rag.errors import EmbeddingServiceError, VectorStoreError
from hybrid_rag.evaluation.archive import pack_documents
from hybrid_rag.evaluation.corpus import sha256
from hybrid_rag.evaluation.dataset import Dataset, Evidence, Question
from hybrid_rag.evaluation.runner import evaluate
from hybrid_rag.index.indexing import Indexer
from hybrid_rag.index.retrieval import SearchMode
from hybrid_rag.jobs.indexing import IndexJobs
from hybrid_rag.models import SearchResult
from hybrid_rag.rag.pipeline import RagService
from hybrid_rag.settings import Settings
from hybrid_rag.storage.database import Database
from hybrid_rag.storage.models import EvaluationOptions, IndexTask


@pytest.fixture
def evaluation_corpus(tmp_path: Path) -> tuple[Path, Path]:
    corpus = tmp_path / "corpus"
    documents = corpus / "documents"
    documents.mkdir(parents=True)
    texts = {
        "numpy.md": "# Arrays\nnumpy.reshape changes array shape.",
        "fastapi.md": "# Web\nFastAPI creates HTTP endpoints.",
        "python.md": "# Python\nGenerators yield items lazily.",
        "four.md": "# Colours\nword0 word1 word2",
        "five.md": "# Shapes\nword3 word4 word5",
        "six.md": "# Numbers\nword6 word7 word8",
    }
    for name, text in texts.items():
        (documents / name).write_text(text)
    manifest = {
        "python_version": "test",
        "archive_url": "https://example.test/docs.zip",
        "archive_sha256": "a" * 64,
        "prepared_at": "now",
        "sections": ["test"],
        "preprocessing": "none",
        "license": "fixture",
        "documents": [
            {
                "name": name,
                "original_path": name,
                "url": f"https://example.test/{name}",
                "sha256": sha256(documents / name),
            }
            for name in texts
        ],
    }
    (corpus / "manifest.json").write_text(json.dumps(manifest))
    dataset = Dataset(
        name="Fixture",
        python_version="test",
        archive_sha256="a" * 64,
        language="en",
        questions=[
            Question(
                id="q1",
                question="numpy array shape",
                answer="numpy.reshape",
                evidence=[
                    Evidence(
                        source="numpy.md",
                        quote="numpy.reshape changes array shape.",
                        url="https://example.test/numpy.md",
                    )
                ],
            ),
            Question(
                id="q2",
                question="fastapi HTTP endpoints",
                answer="FastAPI",
                evidence=[
                    Evidence(
                        source="fastapi.md",
                        quote="FastAPI creates HTTP endpoints.",
                        url="https://example.test/fastapi.md",
                    )
                ],
            ),
        ],
    )
    dataset_path = tmp_path / "questions.json"
    dataset_path.write_text(dataset.model_dump_json())
    return dataset_path, corpus


@pytest.fixture
def jobs(tmp_path: Path, indexer: Indexer, tokenizer: Tokenizer, rag: RagService) -> IndexJobs:
    settings = Settings(data_dir=tmp_path / "state", chunking=ChunkingConfig(24, 3))
    rag.retriever.config = RetrievalConfig()
    return IndexJobs(settings, Database(settings.data_dir / "state.sqlite3"), indexer, tokenizer)


def wait_with_worker(client: ApiClient, jobs: IndexJobs, task_id: str, timeout: float) -> IndexTask:
    assert jobs.run_once()
    task = client.status(task_id)
    if task.status == "failed":
        raise ApiError(task.error or "Indexing failed", "indexing_failed")
    assert task.status == "succeeded"
    return task


def test_six_runs_use_three_isolated_versions_and_write_complete_reports(
    client: ApiClient,
    jobs: IndexJobs,
    evaluation_corpus: tuple[Path, Path],
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    qwen_requests: list[httpx.Request],
) -> None:
    dataset, corpus = evaluation_corpus
    old = tmp_path / "old.md"
    old.write_text("Existing user document.")
    client.index([old])
    jobs.run_once()
    old_version = jobs.current_version()
    cli = RagCLI(client)
    with patch.object(
        client,
        "wait",
        side_effect=lambda task_id, timeout: wait_with_worker(client, jobs, task_id, timeout),
    ):
        message = cli.evaluate(str(dataset), str(corpus), str(tmp_path / "results"))
    folder = next((tmp_path / "results").iterdir())
    assert str(folder) in message
    rows = list(csv.DictReader((folder / "summary.csv").open()))
    assert len(rows) == 6
    assert [(row["chunk_tokens"], row["overlap_tokens"], row["mode"]) for row in rows] == [
        (str(size), str(overlap), mode)
        for size, overlap in [(128, 16), (256, 32), (480, 60)]
        for mode in ["vector", "hybrid"]
    ]
    assert len({row["corpus_version"] for row in rows}) == 3
    assert rows[0]["corpus_version"] == rows[1]["corpus_version"]
    assert all(float(row["recall_at_5"]) == 1 for row in rows)
    details = [json.loads(line) for line in (folder / "details.jsonl").read_text().splitlines()]
    assert len(details) == 12
    assert all(len(item["retrieved"]) == 5 for item in details)
    assert all(item["first_relevant_rank"] == 1 and item["gold"] for item in details)
    manifest = json.loads((folder / "manifest.json").read_text())
    assert manifest["status"] == "completed" and manifest["dataset"]["sha256"] == sha256(dataset)
    assert len(manifest["experiments"]) == 3
    assert manifest["experiments"][0]["index"]["retrieval"]["rrf_k"] == 60
    assert manifest["code"]["source_sha256"]
    assert jobs.current_version() == old_version
    assert [doc.name for doc in jobs.database.documents(old_version or "")] == ["old.md"]
    assert qwen_requests == []
    assert capsys.readouterr().out.count("Recall@5=") == 6


def test_http_service_failure_is_not_counted_as_a_miss(
    client: ApiClient,
    jobs: IndexJobs,
    rag: RagService,
    evaluation_corpus: tuple[Path, Path],
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    dataset, corpus = evaluation_corpus
    retrieve, calls = rag.retriever.retrieve, 0

    def fail_third(query: str, mode: str, version: str | None) -> object:
        nonlocal calls
        calls += 1
        if calls == 3:
            raise VectorStoreError("Qdrant unavailable")
        return retrieve(query, "vector", version)

    with (
        patch.object(
            client,
            "wait",
            side_effect=lambda task_id, timeout: wait_with_worker(client, jobs, task_id, timeout),
        ),
        patch.object(rag.retriever, "retrieve", side_effect=fail_third),
        pytest.raises(ApiError) as error,
    ):
        evaluate(client, dataset, corpus, tmp_path / "results")
    assert error.value.status == 503
    folder = next((tmp_path / "results").iterdir())
    rows = list(csv.DictReader((folder / "summary.csv").open()))
    assert len(rows) == 1 and rows[0]["mode"] == "vector"
    assert len((folder / "details.jsonl").read_text().splitlines()) == 2
    manifest = json.loads((folder / "manifest.json").read_text())
    assert manifest["status"] == "failed"
    assert manifest["error"]["code"] == "service_unavailable"
    assert manifest["experiments"][0]["question_id"] == "q1"
    assert "Evaluation stopped" in capsys.readouterr().err


def test_partial_evaluation_index_is_never_published(
    client: ApiClient,
    jobs: IndexJobs,
    evaluation_corpus: tuple[Path, Path],
) -> None:
    _, corpus = evaluation_corpus
    with pack_documents(list((corpus / "documents").iterdir())) as archive:
        task = client.index_evaluation(
            archive, EvaluationOptions(chunk_tokens=128, overlap_tokens=16)
        )
    with patch.object(
        jobs.indexer.embeddings, "embed_chunks", side_effect=EmbeddingServiceError("E5 offline")
    ):
        jobs.run_once()
    failed = client.status(task.id)
    assert failed.status == "failed" and "E5 offline" in (failed.error or "")
    assert jobs.current_version() is None
    with pytest.raises(ApiError) as error:
        client.search("question", version=failed.target_version)
    assert error.value.status == 404


def test_real_miss_and_first_relevant_rank_are_preserved(
    client: ApiClient,
    jobs: IndexJobs,
    rag: RagService,
    evaluation_corpus: tuple[Path, Path],
    tmp_path: Path,
) -> None:
    dataset, corpus = evaluation_corpus
    retrieve = rag.retriever.retrieve

    def ranked(query: str, mode: SearchMode, version: str | None) -> SearchResult:
        result = retrieve(query, mode, version)
        if "fastapi" in query:
            return SearchResult(result.corpus_version, ())
        hits = result.hits
        return SearchResult(result.corpus_version, (hits[1], hits[2], hits[0], *hits[3:]))

    with (
        patch.object(
            client,
            "wait",
            side_effect=lambda task_id, timeout: wait_with_worker(client, jobs, task_id, timeout),
        ),
        patch.object(rag.retriever, "retrieve", side_effect=ranked),
    ):
        folder = evaluate(client, dataset, corpus, tmp_path / "results")
    rows = list(csv.DictReader((folder / "summary.csv").open()))
    assert all(row["hits"] == "1" and row["recall_at_5"] == "0.5" for row in rows)
    details = [json.loads(line) for line in (folder / "details.jsonl").read_text().splitlines()]
    assert all(item["first_relevant_rank"] == 3 for item in details if item["question_id"] == "q1")
    assert all(
        item["first_relevant_rank"] is None and not item["found"] and item["retrieved"] == []
        for item in details
        if item["question_id"] == "q2"
    )


@pytest.mark.parametrize("problem", ["worker_code", "documents", "chunking", "top_k"])
def test_wrong_index_provenance_stops_evaluation_before_queries(
    client: ApiClient,
    jobs: IndexJobs,
    evaluation_corpus: tuple[Path, Path],
    tmp_path: Path,
    problem: str,
) -> None:
    dataset, corpus = evaluation_corpus
    get_index = client.evaluation_index

    def mismatched(version: str) -> object:
        index = get_index(version)
        if problem == "worker_code":
            index.build.code.source_sha256 = "f" * 64
        elif problem == "documents":
            index.documents.pop()
        elif problem == "chunking":
            index.chunking.chunk_tokens = 200
        else:
            index.retrieval = RetrievalConfig(top_k=3)
        return index

    with (
        patch.object(
            client,
            "wait",
            side_effect=lambda task_id, timeout: wait_with_worker(client, jobs, task_id, timeout),
        ),
        patch.object(client, "evaluation_index", side_effect=mismatched),
        patch.object(client, "search") as search,
        pytest.raises(ApiError),
    ):
        evaluate(client, dataset, corpus, tmp_path / "results")
    search.assert_not_called()
    folder = next((tmp_path / "results").iterdir())
    assert list(csv.DictReader((folder / "summary.csv").open())) == []
    assert json.loads((folder / "manifest.json").read_text())["status"] == "failed"


def test_sqlite_migrates_existing_tasks_without_losing_them(tmp_path: Path) -> None:
    path = tmp_path / "state.sqlite3"
    with sqlite3.connect(path) as connection:
        connection.execute(
            "CREATE TABLE tasks (id TEXT PRIMARY KEY, status TEXT, uploads TEXT, "
            "created_at TEXT, updated_at TEXT, target_version TEXT, corpus_version TEXT, "
            "chunk_count INTEGER, error TEXT)"
        )
        connection.execute(
            "INSERT INTO tasks(id,status,uploads,created_at,updated_at) "
            "VALUES('old','queued','[]','now','now')"
        )
    database = Database(path)
    task = database.get_task("old")
    assert task.status == "queued" and task.evaluation is None
    assert Database(path).get_task("old") == task


def test_bad_dataset_or_changed_corpus_does_not_enqueue_jobs(
    client: ApiClient,
    evaluation_corpus: tuple[Path, Path],
    tmp_path: Path,
) -> None:
    dataset, corpus = evaluation_corpus
    (corpus / "documents/numpy.md").write_text("changed")
    with pytest.raises(ValueError, match="hash mismatch"):
        evaluate(client, dataset, corpus, tmp_path / "results")
    assert client.tasks() == []
