from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import pytest
from tokenizers import Tokenizer

from hybrid_rag.config import ChunkingConfig
from hybrid_rag.errors import VectorStoreError
from hybrid_rag.index.bm25 import BM25Index
from hybrid_rag.index.indexing import Indexer
from hybrid_rag.jobs.indexing import IndexJobs
from hybrid_rag.jobs.worker import worker_lock, worker_running
from hybrid_rag.models import Chunk
from hybrid_rag.settings import Settings
from hybrid_rag.storage.database import Database
from hybrid_rag.storage.files import save_upload
from hybrid_rag.storage.models import IndexTask


@pytest.fixture
def jobs(tmp_path: Path, indexer: Indexer, tokenizer: Tokenizer) -> IndexJobs:
    settings = Settings(data_dir=tmp_path, chunking=ChunkingConfig(24, 3))
    return IndexJobs(settings, Database(tmp_path / "state.sqlite3"), indexer, tokenizer)


def upload(jobs: IndexJobs, name: str, text: str) -> str:
    document = save_upload(jobs.settings.data_dir, name, [text.encode()], 10000)
    return jobs.database.enqueue([document]).id


def test_add_replace_and_restart_preserve_other_documents(jobs: IndexJobs) -> None:
    first = upload(jobs, "first.md", "word0 word1")
    assert jobs.run_once()
    first_task = jobs.database.get_task(first)
    assert first_task.status == "succeeded"
    second = upload(jobs, "second.txt", "word2 word3")
    assert jobs.run_once()
    third = upload(jobs, "first.md", "word4 word5")
    assert jobs.run_once()
    current = jobs.current_version()
    assert current is not None
    _, chunks = jobs.indexer.versions.store.read_corpus(current)
    assert {chunk.source: chunk.text for chunk in chunks.values()} == {
        "first.md": "word4 word5",
        "second.txt": "word2 word3",
    }
    reopened = Database(jobs.database.path)
    assert reopened.get_task(second).status == "succeeded"
    assert reopened.get_task(third).corpus_version == current
    assert len(reopened.documents(current)) == 2
    assert len(jobs.indexer.versions.store.read_corpus(first_task.corpus_version or "")[1]) == 1
    assert not jobs.run_once()


@pytest.mark.parametrize("text", [" \n\t", "<html><script>hidden</script></html>"])
def test_empty_extracted_text_fails_task_without_replacing_index(
    jobs: IndexJobs, text: str
) -> None:
    upload(jobs, "old.md", "word0")
    jobs.run_once()
    version = jobs.current_version()
    task = upload(jobs, "empty.html", text)
    jobs.run_once()
    failed = jobs.database.get_task(task)
    assert failed.status == "failed" and failed.error
    assert jobs.current_version() == version


def test_restart_marks_interrupted_task_failed_and_continues_queue(jobs: IndexJobs) -> None:
    first = upload(jobs, "first.txt", "word0")
    second = upload(jobs, "second.txt", "word1")
    assert jobs.database.claim() is not None
    assert jobs.run_once()
    assert jobs.database.get_task(first).status == "failed"
    assert jobs.database.get_task(second).status == "succeeded"


def test_restart_after_publication_recovers_success(jobs: IndexJobs) -> None:
    task_id = upload(jobs, "first.md", "word0")
    task = jobs.database.claim()
    assert task is not None and task.target_version is not None
    documents = jobs.database.uploads(task_id)
    jobs.database.save_manifest(task.target_version, documents)
    jobs.indexer.index_chunks(jobs.chunks(documents), version=task.target_version)
    jobs.recover()
    recovered = jobs.database.get_task(task_id)
    assert recovered.status == "succeeded" and recovered.chunk_count == 1
    assert recovered.corpus_version == jobs.current_version()


def test_ambiguous_publication_timeout_recovers_success(jobs: IndexJobs) -> None:
    task_id = upload(jobs, "first.md", "word0")
    store = jobs.indexer.versions.store
    publish = store.publish_version

    def publish_then_timeout(version: str) -> None:
        publish(version)
        raise VectorStoreError("Response timed out")

    with patch.object(store, "publish_version", side_effect=publish_then_timeout):
        jobs.run_once()
    assert jobs.database.get_task(task_id).status == "succeeded"


def test_qdrant_failure_keeps_task_pending_recovery(jobs: IndexJobs) -> None:
    task_id = upload(jobs, "first.txt", "word0")
    store = jobs.indexer.versions.store
    with patch.object(store, "current_version", side_effect=VectorStoreError("Offline")):
        with pytest.raises(VectorStoreError):
            jobs.run_once()
    assert jobs.database.get_task(task_id).status == "running"
    assert jobs.database.get_task(task_id).error == "Offline"
    jobs.recover()
    assert jobs.database.get_task(task_id).status == "failed"


def test_two_claims_cannot_start_concurrent_jobs(jobs: IndexJobs) -> None:
    upload(jobs, "one.txt", "word0")
    upload(jobs, "two.txt", "word1")
    with ThreadPoolExecutor(max_workers=2) as executor:
        tasks = list(executor.map(lambda _: jobs.database.claim(), range(2)))
    assert sum(task is not None for task in tasks) == 1


def test_worker_lock_prevents_second_process(tmp_path: Path) -> None:
    assert not worker_running(tmp_path)
    with worker_lock(tmp_path):
        assert worker_running(tmp_path)
        with pytest.raises(RuntimeError, match="already running"):
            with worker_lock(tmp_path):
                pass
    assert not worker_running(tmp_path)


@pytest.mark.parametrize(
    "name",
    ["../escape.txt", "a/../b.md", "/a/b.md", "a//b.md", "a\\b.pdf", "file.exe", "", "bad\n.txt"],
)
def test_unsafe_upload_names(tmp_path: Path, name: str) -> None:
    with pytest.raises(ValueError):
        save_upload(tmp_path, name, [b"text"], 10)


@pytest.mark.parametrize("blocks", [[], [b"too", b"long"]])
def test_upload_limits_leave_no_partial_file(tmp_path: Path, blocks: list[bytes]) -> None:
    with pytest.raises(ValueError):
        save_upload(tmp_path, "file.txt", blocks, 4)
    assert list((tmp_path / "uploads").iterdir()) == []


def test_upload_hash_and_queue_validation(jobs: IndexJobs) -> None:
    first = save_upload(jobs.settings.data_dir, "a.txt", [b"ab", b"cd"], 100)
    second = save_upload(jobs.settings.data_dir, "b.txt", [b"abcd"], 100)
    assert first.sha256 == second.sha256 and first.path == second.path
    with pytest.raises(ValueError):
        jobs.database.enqueue([first, first])
    with pytest.raises(KeyError):
        jobs.database.get_task("unknown")
    with pytest.raises(KeyError):
        jobs.database.uploads("unknown")
    with pytest.raises(ValueError):
        replace(jobs.settings, max_upload_files=-1)


def test_settings_from_environment(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("RAG_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("RAG_COLLECTION_PREFIX", "demo")
    monkeypatch.setenv("QDRANT_URL", "http://qdrant:6333")
    settings = Settings.from_env()
    assert settings.index.active_alias == "demo_current"
    assert settings.index.bm25_cache_dir == tmp_path / "bm25"
    assert settings.index.qdrant_url == "http://qdrant:6333"


def test_progress_is_visible_during_batches_and_publication(jobs: IndexJobs) -> None:
    task_id = upload(jobs, "long.txt", " ".join(f"word{i}" for i in range(90)))
    observed: list[IndexTask] = []
    embed = jobs.indexer.embeddings.embed_chunks
    prepare = jobs.indexer.versions.prepare
    publish = jobs.indexer.versions.publish

    def record_embedding(chunks: Sequence[Chunk]) -> list[list[float]]:
        observed.append(jobs.database.get_task(task_id))
        return embed(chunks)

    def record_prepare(version: str, expected_count: int | None = None) -> BM25Index:
        observed.append(jobs.database.get_task(task_id))
        return prepare(version, expected_count)

    def record_publish(snapshot: BM25Index) -> None:
        observed.append(jobs.database.get_task(task_id))
        publish(snapshot)

    with (
        patch.object(jobs.indexer.embeddings, "embed_chunks", side_effect=record_embedding),
        patch.object(jobs.indexer.versions, "prepare", side_effect=record_prepare),
        patch.object(jobs.indexer.versions, "publish", side_effect=record_publish),
    ):
        jobs.run_once()

    assert len(observed) >= 4
    assert all(task.status == "running" for task in observed)
    assert observed[0].progress.current_document == "long.txt"
    assert observed[0].progress.chunks_indexed == 0
    assert observed[1].progress.chunks_indexed == 2
    assert [task.progress.stage for task in observed[-2:]] == ["building_bm25", "publishing"]
    assert observed[-1].progress.documents_processed == 1
    completed = jobs.database.get_task(task_id)
    assert completed.progress.stage == "completed"
    assert completed.progress.chunks_indexed == completed.chunk_count
    assert Database(jobs.database.path).get_task(task_id).progress == completed.progress


def test_progress_migrates_existing_database_without_losing_tasks(jobs: IndexJobs) -> None:
    task_id = upload(jobs, "one.txt", "word0")
    with jobs.database.connect() as connection:
        connection.execute("ALTER TABLE tasks DROP COLUMN progress")
    reopened = Database(jobs.database.path)
    task = reopened.get_task(task_id)
    assert task.status == "queued" and task.files == ["one.txt"]
    assert task.progress.chunks_indexed == 0
    assert jobs.run_once()
    assert reopened.get_task(task_id).progress.stage == "completed"


def test_upload_file_count_is_unlimited_unless_configured(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("RAG_MAX_UPLOAD_FILES", raising=False)
    assert Settings.from_env().max_upload_files == 0
    monkeypatch.setenv("RAG_MAX_UPLOAD_FILES", "50")
    assert Settings.from_env().max_upload_files == 50
    monkeypatch.setenv("RAG_MAX_UPLOAD_FILES", "0")
    assert Settings.from_env().max_upload_files == 0
    monkeypatch.setenv("RAG_MAX_UPLOAD_FILES", "-1")
    with pytest.raises(ValueError, match="cannot be negative"):
        Settings.from_env()
