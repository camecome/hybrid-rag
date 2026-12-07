import json
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

import httpx
import pytest
from qdrant_client import QdrantClient, models
from qdrant_client.http.exceptions import ResponseHandlingException
from structlog.testing import capture_logs

from hybrid_rag.config import BM25Config, EmbeddingConfig, IndexConfig
from hybrid_rag.errors import (
    EmbeddingServiceError,
    IndexConsistencyError,
    IndexNotReadyError,
    VectorStoreError,
)
from hybrid_rag.index.embeddings import EmbeddingClient
from hybrid_rag.index.indexing import Indexer
from hybrid_rag.index.retrieval import Retriever, SearchMode
from hybrid_rag.index.vector_store import VectorStore, chunk_id
from hybrid_rag.index.versions import CorpusVersions
from hybrid_rag.models import Chunk


def test_index_stores_all_chunks_and_batches_http_requests(
    indexer: Indexer,
    vector_store: VectorStore,
    sample_chunks: list[Chunk],
    embedding_requests: list[httpx.Request],
    index_config: IndexConfig,
) -> None:
    info = indexer.index_chunks(iter(sample_chunks))
    assert info.chunk_count == 3
    assert info.dimensions == 3
    assert info.embedding_model == "intfloat/multilingual-e5-small"
    assert vector_store.current_version() == info.version
    restored_info, chunks = vector_store.read_corpus(info.version)
    assert restored_info == info
    assert chunks == {chunk_id(chunk): chunk for chunk in sample_chunks}
    assert [len(json.loads(request.content)["input"]) for request in embedding_requests] == [2, 1]
    assert (index_config.bm25_cache_dir / f"{info.version}.json").is_file()


@pytest.mark.parametrize("mode", ["vector", "bm25", "hybrid"])
def test_search_returns_sources_from_published_corpus(
    indexer: Indexer,
    retriever: Retriever,
    sample_chunks: list[Chunk],
    mode: SearchMode,
) -> None:
    info = indexer.index_chunks(sample_chunks)
    result = retriever.retrieve("NUMPY reshape", mode=mode)
    assert result.corpus_version == info.version
    assert result.hits[0].chunk == sample_chunks[1]
    assert result.hits[0].source_id == chunk_id(sample_chunks[1])
    assert len(result.hits) <= 2


def test_hybrid_fuses_lexical_and_vector_candidates(
    indexer: Indexer,
    retriever: Retriever,
    embeddings: EmbeddingClient,
    sample_chunks: list[Chunk],
) -> None:
    indexer.index_chunks(sample_chunks)
    with patch.object(embeddings, "embed_query", return_value=[1.0, 0.0, 0.0]):
        vector = retriever.retrieve("numpy reshape", mode="vector")
        hybrid = retriever.retrieve("numpy reshape", mode="hybrid")
    assert vector.hits[0].chunk.source == "python.md"
    assert hybrid.hits[0].chunk.source == "numpy.md"


def test_lexical_search_does_not_call_model_and_can_return_no_hits(
    indexer: Indexer,
    retriever: Retriever,
    sample_chunks: list[Chunk],
    embedding_requests: list[httpx.Request],
) -> None:
    indexer.index_chunks(sample_chunks)
    embedding_requests.clear()
    assert retriever.retrieve("unknownterm", mode="bm25").hits == ()
    assert retriever.retrieve("generators", mode="bm25").hits
    assert embedding_requests == []


def test_empty_index_and_blank_query_are_rejected_before_embedding(
    retriever: Retriever,
    embedding_requests: list[httpx.Request],
) -> None:
    with pytest.raises(IndexNotReadyError, match="Upload documents"):
        retriever.retrieve("question")
    with pytest.raises(ValueError, match="non-whitespace"):
        retriever.retrieve(" \n\t")
    assert embedding_requests == []


def test_empty_corpus_does_not_create_collection(indexer: Indexer, qdrant: QdrantClient) -> None:
    with pytest.raises(ValueError, match="empty index"):
        indexer.index_chunks([])
    assert qdrant.get_collections().collections == []


def test_duplicate_chunks_do_not_replace_current_version(
    indexer: Indexer,
    vector_store: VectorStore,
    sample_chunks: list[Chunk],
) -> None:
    info = indexer.index_chunks(sample_chunks)
    with pytest.raises(ValueError, match="duplicate"):
        indexer.index_chunks(sample_chunks + sample_chunks[:1])
    assert vector_store.current_version() == info.version


def test_embedding_failure_preserves_previous_index(
    indexer: Indexer,
    vector_store: VectorStore,
    retriever: Retriever,
    embeddings: EmbeddingClient,
    sample_chunks: list[Chunk],
) -> None:
    old = indexer.index_chunks(sample_chunks)
    original = embeddings.embed_chunks
    with (
        patch.object(
            embeddings,
            "embed_chunks",
            side_effect=[original(sample_chunks[:2]), EmbeddingServiceError("offline")],
        ),
        capture_logs() as logs,
    ):
        with pytest.raises(EmbeddingServiceError):
            indexer.index_chunks(sample_chunks)
    assert logs[-1]["event"] == "indexing_failed"
    assert vector_store.current_version() == old.version
    assert retriever.retrieve("numpy").corpus_version == old.version


def test_cache_write_failure_prevents_publication(
    indexer: Indexer,
    vector_store: VectorStore,
    sample_chunks: list[Chunk],
) -> None:
    old = indexer.index_chunks(sample_chunks)
    with patch.object(Path, "replace", side_effect=OSError("disk full")):
        with pytest.raises(IndexConsistencyError, match="save the BM25 cache"):
            indexer.index_chunks(sample_chunks[:1])
    assert vector_store.current_version() == old.version


def test_cache_cleanup_failure_does_not_hide_the_original_error(
    indexer: Indexer,
    vector_store: VectorStore,
    sample_chunks: list[Chunk],
) -> None:
    old = indexer.index_chunks(sample_chunks)
    with (
        patch.object(Path, "replace", side_effect=OSError("disk full")),
        patch.object(Path, "unlink", side_effect=PermissionError("cannot remove temporary file")),
        capture_logs() as logs,
    ):
        with pytest.raises(IndexConsistencyError, match="disk full"):
            indexer.index_chunks(sample_chunks[:1])
    assert vector_store.current_version() == old.version
    assert any(log["event"] == "bm25_cache_cleanup_failed" for log in logs)


def test_qdrant_failure_is_not_an_empty_search_or_lexical_fallback(
    indexer: Indexer,
    retriever: Retriever,
    qdrant: QdrantClient,
    sample_chunks: list[Chunk],
) -> None:
    indexer.index_chunks(sample_chunks)
    failure = ResponseHandlingException(httpx.ConnectError("offline"))
    with patch.object(qdrant, "query_points", side_effect=failure), capture_logs() as logs:
        with pytest.raises(VectorStoreError, match="Qdrant"):
            retriever.retrieve("numpy")
    assert logs[-1]["event"] == "qdrant_request_failed"


def test_qdrant_write_failure_preserves_current_version(
    indexer: Indexer,
    vector_store: VectorStore,
    qdrant: QdrantClient,
    sample_chunks: list[Chunk],
) -> None:
    old = indexer.index_chunks(sample_chunks)
    failure = ResponseHandlingException(httpx.ReadTimeout("timeout"))
    with patch.object(qdrant, "upsert", side_effect=failure):
        with pytest.raises(VectorStoreError):
            indexer.index_chunks(sample_chunks[:1])
    assert vector_store.current_version() == old.version


def test_query_keeps_its_snapshot_when_publication_happens_mid_request(
    indexer: Indexer,
    retriever: Retriever,
    vector_store: VectorStore,
    embeddings: EmbeddingClient,
    sample_chunks: list[Chunk],
) -> None:
    old = indexer.index_chunks(sample_chunks)
    text = "numpy describes an entirely different corpus."
    new_chunk = Chunk("new.md", text, 0, 0, len(text), "New")
    original = embeddings.embed_query

    def publish_during_embedding(query: str) -> list[float]:
        indexer.index_chunks([new_chunk])
        return original(query)

    with patch.object(embeddings, "embed_query", side_effect=publish_during_embedding):
        result = retriever.retrieve("numpy")
    assert vector_store.current_version() != old.version
    assert result.corpus_version == old.version
    assert result.hits[0].chunk.source == "numpy.md"
    assert all(hit.chunk.source != "new.md" for hit in result.hits)
    assert retriever.retrieve("different", mode="bm25").hits[0].chunk.source == "new.md"


def test_explicit_version_stays_available_after_reindexing(
    indexer: Indexer,
    retriever: Retriever,
    sample_chunks: list[Chunk],
) -> None:
    old = indexer.index_chunks(sample_chunks)
    new = indexer.index_chunks(sample_chunks[:1])
    assert old.version != new.version
    assert retriever.retrieve("numpy", version=old.version, mode="bm25").hits
    assert retriever.retrieve("numpy", mode="bm25").hits == ()


def test_new_reader_reuses_snapshot_and_recovers_missing_cache(
    indexer: Indexer,
    vector_store: VectorStore,
    embeddings: EmbeddingClient,
    sample_chunks: list[Chunk],
    index_config: IndexConfig,
) -> None:
    info = indexer.index_chunks(sample_chunks)
    reader = Retriever(embeddings, CorpusVersions(vector_store))
    assert reader.retrieve("numpy").corpus_version == info.version
    (index_config.bm25_cache_dir / f"{info.version}.json").unlink()
    recovered = Retriever(embeddings, CorpusVersions(vector_store)).retrieve("numpy")
    assert recovered.corpus_version == info.version
    assert recovered.hits[0].chunk.source == "numpy.md"


@pytest.mark.parametrize("corruption", ["invalid-json", "wrong-version", "duplicate-ids"])
def test_corrupt_cache_is_rebuilt_from_the_same_qdrant_collection(
    indexer: Indexer,
    vector_store: VectorStore,
    embeddings: EmbeddingClient,
    sample_chunks: list[Chunk],
    index_config: IndexConfig,
    corruption: str,
) -> None:
    info = indexer.index_chunks(sample_chunks)
    path = index_config.bm25_cache_dir / f"{info.version}.json"
    data = json.loads(path.read_text())
    if corruption == "invalid-json":
        path.write_text("broken", encoding="utf-8")
    else:
        if corruption == "wrong-version":
            data["info"]["version"] = uuid4().hex
        else:
            data["source_ids"][1] = data["source_ids"][0]
        path.write_text(json.dumps(data), encoding="utf-8")
    with capture_logs() as logs:
        result = Retriever(embeddings, CorpusVersions(vector_store)).retrieve("numpy")
    assert result.corpus_version == info.version
    assert result.hits[0].chunk.source == "numpy.md"
    assert any(log["event"] == "bm25_cache_invalid" for log in logs)


def test_recovery_does_not_hide_qdrant_failure(
    indexer: Indexer,
    vector_store: VectorStore,
    qdrant: QdrantClient,
    sample_chunks: list[Chunk],
    index_config: IndexConfig,
) -> None:
    info = indexer.index_chunks(sample_chunks)
    (index_config.bm25_cache_dir / f"{info.version}.json").unlink()
    with patch.object(
        qdrant, "scroll", side_effect=ResponseHandlingException(httpx.ReadTimeout("offline"))
    ):
        with pytest.raises(VectorStoreError):
            CorpusVersions(vector_store).load(info.version)


def test_embedding_model_mismatch_is_rejected(
    indexer: Indexer,
    versions: CorpusVersions,
    embedding_http: httpx.Client,
    sample_chunks: list[Chunk],
) -> None:
    indexer.index_chunks(sample_chunks)
    client = EmbeddingClient(EmbeddingConfig(model="different-model", dimensions=3), embedding_http)
    with pytest.raises(IndexConsistencyError, match="embedding model"):
        Retriever(client, versions).retrieve("numpy")


def test_timeout_after_alias_switch_keeps_the_complete_new_version(
    indexer: Indexer,
    vector_store: VectorStore,
    qdrant: QdrantClient,
    retriever: Retriever,
    sample_chunks: list[Chunk],
) -> None:
    old = indexer.index_chunks(sample_chunks)
    original = vector_store.publish_version

    def publish_then_timeout(version: str) -> None:
        original(version)
        raise VectorStoreError("Response timed out after publication")

    with patch.object(vector_store, "publish_version", side_effect=publish_then_timeout):
        with pytest.raises(VectorStoreError):
            indexer.index_chunks(sample_chunks[:1])
    current = vector_store.current_version()
    assert current != old.version
    assert qdrant.collection_exists(vector_store.collection_name(current))
    result = retriever.retrieve("generators")
    assert result.corpus_version == current
    assert result.hits[0].chunk.source == "python.md"


def test_persistent_qdrant_survives_restart(
    tmp_path: Path,
    index_config: IndexConfig,
    embeddings: EmbeddingClient,
    sample_chunks: list[Chunk],
) -> None:
    location = tmp_path / "qdrant"
    first = QdrantClient(path=str(location))
    try:
        store = VectorStore(index_config, first)
        info = Indexer(embeddings, CorpusVersions(store), BM25Config(k1=2)).index_chunks(
            sample_chunks
        )
    finally:
        first.close()
    (index_config.bm25_cache_dir / f"{info.version}.json").unlink()
    second = QdrantClient(path=str(location))
    try:
        store = VectorStore(index_config, second)
        versions = CorpusVersions(store)
        result = Retriever(embeddings, versions).retrieve("numpy")
        assert result.corpus_version == info.version
        assert result.hits[0].chunk.source == "numpy.md"
        assert versions.load(info.version).data.info.bm25_config.k1 == 2
    finally:
        second.close()


def test_metadata_is_preserved_including_pdf_page_ranges(
    indexer: Indexer,
    vector_store: VectorStore,
    sample_chunks: list[Chunk],
) -> None:
    chunk = replace(sample_chunks[0], source="guide.pdf", page_start=2, page_end=3, section_index=4)
    info = indexer.index_chunks([chunk])
    assert vector_store.get_chunks(info.version, [chunk_id(chunk)])[chunk_id(chunk)] == chunk


def test_missing_source_and_wrong_payload_version_are_errors(
    indexer: Indexer,
    vector_store: VectorStore,
    qdrant: QdrantClient,
    sample_chunks: list[Chunk],
) -> None:
    info = indexer.index_chunks(sample_chunks)
    with pytest.raises(IndexConsistencyError, match="missing chunks"):
        vector_store.get_chunks(info.version, [str(uuid4())])
    source_id = chunk_id(sample_chunks[0])
    qdrant.set_payload(
        vector_store.collection_name(info.version), {"version": uuid4().hex}, [source_id]
    )
    with pytest.raises(IndexConsistencyError, match="another corpus version"):
        vector_store.get_chunks(info.version, [source_id])


def test_alias_to_foreign_collection_is_rejected(
    vector_store: VectorStore, qdrant: QdrantClient
) -> None:
    qdrant.create_collection(
        "foreign", vectors_config=models.VectorParams(size=3, distance=models.Distance.COSINE)
    )
    qdrant.update_collection_aliases(
        [
            models.CreateAliasOperation(
                create_alias=models.CreateAlias(
                    collection_name="foreign",
                    alias_name=vector_store.config.active_alias,
                )
            )
        ]
    )
    with pytest.raises(IndexConsistencyError, match="unexpected collection"):
        vector_store.current_version()


def test_version_paths_cannot_escape_cache_directory(versions: CorpusVersions) -> None:
    with pytest.raises(ValueError, match="identifier"):
        versions.load("../../other")
