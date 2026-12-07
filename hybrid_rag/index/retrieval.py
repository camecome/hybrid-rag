from time import perf_counter
from typing import Literal

import structlog

from hybrid_rag.config import RetrievalConfig
from hybrid_rag.errors import IndexConsistencyError
from hybrid_rag.index.embeddings import EmbeddingClient
from hybrid_rag.index.fusion import reciprocal_rank_fusion
from hybrid_rag.index.versions import CorpusVersions
from hybrid_rag.models import SearchHit, SearchResult

logger = structlog.get_logger(__name__)
SearchMode = Literal["vector", "bm25", "hybrid"]


class Retriever:
    def __init__(
        self,
        embeddings: EmbeddingClient,
        versions: CorpusVersions,
        config: RetrievalConfig | None = None,
    ) -> None:
        self.embeddings = embeddings
        self.versions = versions
        self.config = config or RetrievalConfig()

    def retrieve(
        self, query: str, mode: SearchMode = "hybrid", version: str | None = None
    ) -> SearchResult:
        query = query.strip()
        if not query:
            raise ValueError("The question must contain non-whitespace text.")
        if mode not in {"vector", "bm25", "hybrid"}:
            raise ValueError("Choose vector, bm25, or hybrid search.")
        started = perf_counter()
        store = self.versions.store
        # Resolve the alias once; all subsequent reads use the same collection.
        version = version if version is not None else store.current_version()
        snapshot = self.versions.load(version)
        info = snapshot.data.info
        if mode != "bm25" and (
            info.embedding_model != self.embeddings.config.model
            or info.dimensions != self.embeddings.config.dimensions
        ):
            raise IndexConsistencyError(
                "The embedding model does not match the model used by this index."
            )
        vector_ranking: list[tuple[str, float]] = []
        lexical_ranking: list[tuple[str, float]] = []
        if mode in {"vector", "hybrid"}:
            vector = self.embeddings.embed_query(query)
            vector_ranking = store.search(version, vector, self.config.candidates)
        if mode in {"bm25", "hybrid"}:
            lexical_ranking = snapshot.search(query, self.config.candidates)
        if mode == "hybrid":
            ranking = reciprocal_rank_fusion(
                [
                    [source_id for source_id, _ in vector_ranking],
                    [source_id for source_id, _ in lexical_ranking],
                ],
                k=self.config.rrf_k,
            )
        else:
            ranking = vector_ranking if mode == "vector" else lexical_ranking
        ranking = ranking[: self.config.top_k]
        chunks = store.get_chunks(version, [source_id for source_id, _ in ranking])
        hits = tuple(SearchHit(source_id, chunks[source_id], score) for source_id, score in ranking)
        logger.debug(
            "retrieval_scores",
            corpus_version=version,
            vector_ranking=vector_ranking,
            bm25_ranking=lexical_ranking,
        )
        logger.info(
            "retrieval_completed",
            corpus_version=version,
            search_type=mode,
            vector_candidates=len(vector_ranking),
            bm25_candidates=len(lexical_ranking),
            result_count=len(hits),
            duration_ms=round((perf_counter() - started) * 1000, 2),
        )
        return SearchResult(version, hits)
