from collections.abc import Sequence
from time import perf_counter

import httpx
import structlog
from pydantic import BaseModel, FiniteFloat, StrictInt, ValidationError

from hybrid_rag.config import EmbeddingConfig
from hybrid_rag.errors import EmbeddingServiceError
from hybrid_rag.ingest.chunking import format_passage
from hybrid_rag.models import Chunk

logger = structlog.get_logger(__name__)


class _Embedding(BaseModel):
    index: StrictInt
    embedding: list[FiniteFloat]


class _Response(BaseModel):
    data: list[_Embedding]


class EmbeddingClient:
    def __init__(
        self, config: EmbeddingConfig | None = None, http_client: httpx.Client | None = None
    ) -> None:
        self.config = config or EmbeddingConfig()
        self._owns_client = http_client is None
        self._http = http_client or httpx.Client(timeout=self.config.timeout_seconds)

    def close(self) -> None:
        if self._owns_client:
            self._http.close()

    def embed_chunks(self, chunks: Sequence[Chunk]) -> list[list[float]]:
        if any(not chunk.text.strip() for chunk in chunks):
            raise ValueError("Нельзя вычислить эмбеддинг пустого чанка.")
        return self._embed([format_passage(chunk.text, chunk.heading) for chunk in chunks])

    def embed_query(self, query: str) -> list[float]:
        query = query.strip()
        if not query:
            raise ValueError("Вопрос не может быть пустым или состоять из пробелов.")
        return self._embed([f"query: {query}"])[0]

    def _embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        started = perf_counter()
        try:
            response = self._http.post(
                f"{self.config.base_url.rstrip('/')}/embeddings",
                headers={"Authorization": f"Bearer {self.config.api_key}"},
                json={"model": self.config.model, "input": texts, "encoding_format": "float"},
                timeout=self.config.timeout_seconds,
            )
            response.raise_for_status()
            data = _Response.model_validate_json(response.content).data
            data.sort(key=lambda item: item.index)
            if [item.index for item in data] != list(range(len(texts))):
                raise ValueError("Сервер вернул неполный набор эмбеддингов или неверные индексы.")
            vectors = [item.embedding for item in data]
            if any(len(vector) != self.config.dimensions for vector in vectors):
                raise ValueError(
                    "Размерность ответа сервера не совпадает с настройкой эмбеддингов."
                )
            if any(not any(vector) for vector in vectors):
                raise ValueError("Сервер вернул нулевой вектор эмбеддинга.")
        except (httpx.HTTPError, ValidationError, ValueError) as error:
            logger.error(
                "embedding_request_failed",
                model=self.config.model,
                error_type=type(error).__name__,
                error=str(error),
            )
            raise EmbeddingServiceError(f"Ошибка сервера эмбеддингов: {error}") from error
        logger.info(
            "embeddings_computed",
            model=self.config.model,
            chunk_count=len(texts),
            duration_ms=round((perf_counter() - started) * 1000, 2),
        )
        return vectors
