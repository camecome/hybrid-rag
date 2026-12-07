import json
import re
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict
from uuid import NAMESPACE_URL, uuid5

import httpx
import structlog
from pydantic import BaseModel, ValidationError
from qdrant_client import QdrantClient, models
from qdrant_client.conversions.common_types import PointId
from qdrant_client.http.exceptions import ResponseHandlingException, UnexpectedResponse

from hybrid_rag.config import BM25Config, IndexConfig
from hybrid_rag.errors import IndexConsistencyError, IndexNotReadyError, VectorStoreError
from hybrid_rag.models import Chunk, CorpusInfo

logger = structlog.get_logger(__name__)


class _Payload(BaseModel):
    version: str
    embedding_model: str
    bm25_config: BM25Config
    chunk: Chunk


def chunk_id(chunk: Chunk) -> str:
    content = json.dumps(asdict(chunk), sort_keys=True, ensure_ascii=False)
    return str(uuid5(NAMESPACE_URL, content))


@contextmanager
def qdrant_request(operation: str) -> Iterator[None]:
    try:
        yield
    except (UnexpectedResponse, ResponseHandlingException, httpx.HTTPError, ValueError) as error:
        logger.error("qdrant_request_failed", operation=operation, error=str(error))
        raise VectorStoreError(f"Qdrant failed during {operation}: {error}") from error


def parse_payload(payload: dict[str, object] | None, version: str) -> _Payload:
    try:
        result = _Payload.model_validate(payload)
    except ValidationError as error:
        raise IndexConsistencyError("Chunk text or metadata in Qdrant is corrupted.") from error
    if result.version != version:
        raise IndexConsistencyError(
            "The Qdrant collection contains a chunk from another corpus version."
        )
    return result


class VectorStore:
    def __init__(
        self, config: IndexConfig | None = None, client: QdrantClient | None = None
    ) -> None:
        self.config = config or IndexConfig()
        self._owns_client = client is None
        self._client = client or QdrantClient(
            url=self.config.qdrant_url,
            api_key=self.config.qdrant_api_key,
            timeout=self.config.timeout_seconds,
            prefer_grpc=False,
            check_compatibility=False,
        )

    def close(self) -> None:
        if self._owns_client:
            self._client.close()

    def collection_name(self, version: str) -> str:
        if not re.fullmatch(r"[0-9a-f]{32}", version):
            raise ValueError("Invalid corpus version identifier.")
        return f"{self.config.collection_prefix}_{version}"

    def create_version(self, version: str, dimensions: int) -> None:
        name = self.collection_name(version)
        with qdrant_request("create_collection"):
            created = self._client.create_collection(
                collection_name=name,
                vectors_config=models.VectorParams(
                    size=dimensions, distance=models.Distance.COSINE
                ),
            )
        if not created:
            raise VectorStoreError("Qdrant did not confirm collection creation.")

    def has_version(self, version: str) -> bool:
        with qdrant_request("collection_exists"):
            return self._client.collection_exists(self.collection_name(version))

    def get_chunk(self, version: str, source_id: str) -> Chunk | None:
        with qdrant_request("retrieve_source"):
            records = self._client.retrieve(
                collection_name=self.collection_name(version),
                ids=[source_id],
                with_payload=True,
                with_vectors=False,
            )
        return parse_payload(records[0].payload, version).chunk if records else None

    def upsert(
        self,
        version: str,
        chunks: dict[str, Chunk],
        vectors: list[list[float]],
        embedding_model: str,
        bm25_config: BM25Config,
    ) -> None:
        if len(chunks) != len(vectors):
            raise ValueError("The chunk count does not match the embedding count.")
        points = [
            models.PointStruct(
                id=source_id,
                vector=vector,
                payload=_Payload(
                    version=version,
                    embedding_model=embedding_model,
                    bm25_config=bm25_config,
                    chunk=chunk,
                ).model_dump(mode="json"),
            )
            for (source_id, chunk), vector in zip(chunks.items(), vectors, strict=True)
        ]
        name = self.collection_name(version)
        with qdrant_request("upsert"):
            result = self._client.upsert(collection_name=name, points=points, wait=True)
        if result.status != models.UpdateStatus.COMPLETED:
            raise VectorStoreError("Qdrant did not confirm that all chunks were written.")

    def current_version(self) -> str:
        with qdrant_request("get_aliases"):
            aliases = self._client.get_aliases().aliases
        for alias in aliases:
            if alias.alias_name == self.config.active_alias:
                prefix = f"{self.config.collection_prefix}_"
                if not alias.collection_name.startswith(prefix):
                    raise IndexConsistencyError(
                        "The Qdrant alias points to an unexpected collection."
                    )
                version = alias.collection_name[len(prefix) :]
                if not re.fullmatch(r"[0-9a-f]{32}", version):
                    raise IndexConsistencyError(
                        "The Qdrant alias contains an invalid corpus version."
                    )
                return version
        raise IndexNotReadyError("The index is not ready. Upload documents first.")

    def publish_version(self, version: str) -> None:
        name = self.collection_name(version)
        with qdrant_request("publish_alias"):
            aliases = self._client.get_aliases().aliases
            operations: list[models.DeleteAliasOperation | models.CreateAliasOperation] = []
            if any(alias.alias_name == self.config.active_alias for alias in aliases):
                operations.append(
                    models.DeleteAliasOperation(
                        delete_alias=models.DeleteAlias(alias_name=self.config.active_alias)
                    )
                )
            operations.append(
                models.CreateAliasOperation(
                    create_alias=models.CreateAlias(
                        collection_name=name, alias_name=self.config.active_alias
                    )
                )
            )
            # Delete and recreate the alias in one atomic operation.
            published = self._client.update_collection_aliases(change_aliases_operations=operations)
        if not published:
            raise VectorStoreError("Qdrant did not confirm the corpus version switch.")

    def read_corpus(self, version: str) -> tuple[CorpusInfo, dict[str, Chunk]]:
        name = self.collection_name(version)
        with qdrant_request("read_corpus_metadata"):
            parameters = self._client.get_collection(name).config.params.vectors
            expected_count = self._client.count(name, exact=True).count
        if not isinstance(parameters, models.VectorParams):
            raise IndexConsistencyError(
                "The Qdrant collection must contain one dense vector per point."
            )
        chunks: dict[str, Chunk] = {}
        first: _Payload | None = None
        offset: PointId | None = None
        while True:
            with qdrant_request("scroll"):
                records, offset = self._client.scroll(
                    collection_name=name,
                    limit=self.config.batch_size,
                    offset=offset,
                    with_payload=True,
                    with_vectors=False,
                )
            for record in records:
                payload = parse_payload(record.payload, version)
                if first is None:
                    first = payload
                if (
                    payload.embedding_model != first.embedding_model
                    or payload.bm25_config != first.bm25_config
                ):
                    raise IndexConsistencyError(
                        "Chunks in the same version have different index settings."
                    )
                chunks[str(record.id)] = payload.chunk
            if offset is None:
                break
        if first is None or len(chunks) != expected_count:
            raise IndexConsistencyError("The Qdrant collection is empty or was not fully read.")
        info = CorpusInfo(
            version, first.embedding_model, parameters.size, len(chunks), first.bm25_config
        )
        return info, chunks

    def search(self, version: str, vector: list[float], limit: int) -> list[tuple[str, float]]:
        name = self.collection_name(version)
        with qdrant_request("query_points"):
            result = self._client.query_points(
                collection_name=name,
                query=vector,
                limit=limit,
                with_payload=False,
            )
        return [(str(point.id), point.score) for point in result.points]

    def get_chunks(self, version: str, source_ids: list[str]) -> dict[str, Chunk]:
        if not source_ids:
            return {}
        name = self.collection_name(version)
        with qdrant_request("retrieve"):
            records = self._client.retrieve(
                collection_name=name,
                ids=source_ids,
                with_payload=True,
                with_vectors=False,
            )
        chunks = {
            str(record.id): parse_payload(record.payload, version).chunk for record in records
        }
        if set(chunks) != set(source_ids):
            raise IndexConsistencyError(
                "Qdrant is missing chunks referenced by this index version."
            )
        return chunks
