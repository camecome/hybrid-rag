import math
import re
from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class ChunkingConfig:
    max_tokens: int = 400
    overlap_tokens: int = 50
    model_max_tokens: int = 512
    tokenizer_name: str = "intfloat/multilingual-e5-small"

    def __post_init__(self) -> None:
        if not 0 < self.max_tokens <= self.model_max_tokens:
            raise ValueError("Размер чанка должен быть положительным и не превышать лимит модели.")
        if not 0 <= self.overlap_tokens < self.max_tokens:
            raise ValueError("Перекрытие должно быть неотрицательным и меньше размера чанка.")


@dataclass(frozen=True)
class PdfHeadingConfig:
    large_font_ratio: float = 1.25
    bold_font_ratio: float = 1.1
    max_chars: int = 120
    max_words: int = 16
    margin_fraction: float = 0.08
    repeated_page_fraction: float = 0.6


@dataclass(frozen=True)
class EmbeddingConfig:
    base_url: str = "http://localhost:8001/v1"
    model: str = "intfloat/multilingual-e5-small"
    dimensions: int = 384
    timeout_seconds: float = 30.0
    api_key: str = field(default="local", repr=False)

    def __post_init__(self) -> None:
        if not self.base_url.startswith(("http://", "https://")):
            raise ValueError("Адрес сервера эмбеддингов должен начинаться с http:// или https://.")
        if not self.model.strip() or self.dimensions <= 0:
            raise ValueError("Укажите модель и положительную размерность эмбеддингов.")
        if not math.isfinite(self.timeout_seconds) or self.timeout_seconds <= 0:
            raise ValueError("Таймаут сервера эмбеддингов должен быть конечным и положительным.")


@dataclass(frozen=True)
class IndexConfig:
    qdrant_url: str = "http://localhost:6333"
    qdrant_api_key: str | None = field(default=None, repr=False)
    timeout_seconds: int = 10
    collection_prefix: str = "hybrid_rag"
    active_alias: str = "hybrid_rag_current"
    bm25_cache_dir: Path = Path("data/bm25")
    batch_size: int = 32

    def __post_init__(self) -> None:
        if self.timeout_seconds <= 0 or self.batch_size <= 0:
            raise ValueError("Таймаут Qdrant и размер пакета должны быть положительными.")
        for name in (self.collection_prefix, self.active_alias):
            if not re.fullmatch(r"[a-zA-Z0-9_-]+", name):
                raise ValueError("Имена коллекций и alias могут содержать буквы, цифры, _ и -.")


@dataclass(frozen=True)
class BM25Config:
    k1: float = 1.5
    b: float = 0.75
    delta: float = 1.0

    def __post_init__(self) -> None:
        if not all(math.isfinite(value) for value in (self.k1, self.b, self.delta)):
            raise ValueError("Параметры BM25 должны быть конечными числами.")
        if self.k1 <= 0 or not 0 <= self.b <= 1 or self.delta < 0:
            raise ValueError("Для BM25 нужны k1 > 0, 0 <= b <= 1 и delta >= 0.")


@dataclass(frozen=True)
class RetrievalConfig:
    candidates: int = 20
    top_k: int = 5
    rrf_k: int = 60

    def __post_init__(self) -> None:
        if not 0 < self.top_k <= self.candidates or self.rrf_k < 0:
            raise ValueError("Для поиска нужны 0 < top_k <= candidates и rrf_k >= 0.")
