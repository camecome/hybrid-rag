from dataclasses import dataclass

from hybrid_rag.config import BM25Config


@dataclass(frozen=True)
class PageSpan:
    """Диапазон [start, end) в извлечённом тексте раздела; страницы нумеруются с 1."""

    page: int
    start: int
    end: int


@dataclass(frozen=True)
class Section:
    source: str
    text: str
    heading: str | None = None
    pages: tuple[PageSpan, ...] = ()


@dataclass(frozen=True)
class Chunk:
    source: str
    text: str
    section_index: int
    start_char: int
    end_char: int
    heading: str | None = None
    page_start: int | None = None
    page_end: int | None = None


@dataclass(frozen=True)
class CorpusInfo:
    version: str
    embedding_model: str
    dimensions: int
    chunk_count: int
    bm25_config: BM25Config


@dataclass(frozen=True)
class SearchHit:
    source_id: str
    chunk: Chunk
    score: float


@dataclass(frozen=True)
class SearchResult:
    corpus_version: str
    hits: tuple[SearchHit, ...]
