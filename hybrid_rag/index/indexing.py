from collections.abc import Callable, Iterable
from itertools import islice
from time import perf_counter
from typing import Literal
from uuid import uuid4

import structlog

from hybrid_rag.config import BM25Config
from hybrid_rag.errors import (
    EmbeddingServiceError,
    IndexConsistencyError,
    VectorStoreError,
)
from hybrid_rag.index.embeddings import EmbeddingClient
from hybrid_rag.index.vector_store import chunk_id
from hybrid_rag.index.versions import CorpusVersions
from hybrid_rag.models import Chunk, CorpusInfo

logger = structlog.get_logger(__name__)
IndexStage = Literal["indexing", "building_bm25", "publishing"]


class Indexer:
    def __init__(
        self,
        embeddings: EmbeddingClient,
        versions: CorpusVersions,
        bm25_config: BM25Config | None = None,
    ) -> None:
        self.embeddings = embeddings
        self.versions = versions
        self.bm25_config = bm25_config or BM25Config()

    def index_chunks(
        self,
        chunks: Iterable[Chunk],
        *,
        version: str | None = None,
        activate: bool = True,
        on_progress: Callable[[IndexStage, int], None] | None = None,
    ) -> CorpusInfo:
        """Build a complete corpus version without changing existing versions."""
        store = self.versions.store
        version = version or uuid4().hex
        started = perf_counter()
        seen: set[str] = set()
        logger.info("indexing_started", corpus_version=version)
        try:
            iterator = iter(chunks)
            batch = list(islice(iterator, store.config.batch_size))
            if not batch:
                raise ValueError("Cannot build an empty index. Upload documents first.")
            store.create_version(version, self.embeddings.config.dimensions)
            while batch:
                records = {chunk_id(chunk): chunk for chunk in batch}
                if len(records) != len(batch) or seen.intersection(records):
                    raise ValueError("The corpus contains duplicate chunks.")
                vectors = self.embeddings.embed_chunks(batch)
                store.upsert(
                    version, records, vectors, self.embeddings.config.model, self.bm25_config
                )
                seen.update(records)
                if on_progress is not None:
                    on_progress("indexing", len(seen))
                batch = list(islice(iterator, store.config.batch_size))
            if on_progress is not None:
                on_progress("building_bm25", len(seen))
            snapshot = self.versions.prepare(version, expected_count=len(seen))
            if activate:
                if on_progress is not None:
                    on_progress("publishing", len(seen))
                self.versions.publish(snapshot)
        except (
            EmbeddingServiceError,
            IndexConsistencyError,
            VectorStoreError,
            OSError,
            ValueError,
        ) as error:
            # A publication timeout may follow a successful alias switch; keep the collection.
            logger.error("indexing_failed", corpus_version=version, error=str(error))
            raise
        logger.info(
            "indexing_completed",
            corpus_version=version,
            chunk_count=len(seen),
            duration_ms=round((perf_counter() - started) * 1000, 2),
        )
        return snapshot.data.info
