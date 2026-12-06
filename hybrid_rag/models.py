from dataclasses import dataclass
from typing import Literal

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


@dataclass(frozen=True)
class ChatMessage:
    role: Literal["system", "user"]
    content: str


@dataclass(frozen=True)
class SourceExcerpt:
    """Текст, переданный LLM; смещения относятся к исходному Section.text."""

    number: int
    source_id: str
    chunk: Chunk
    text: str
    start_char: int
    end_char: int

    @property
    def truncated(self) -> bool:
        return self.start_char != self.chunk.start_char or self.end_char != self.chunk.end_char


@dataclass(frozen=True)
class PreparedPrompt:
    messages: tuple[ChatMessage, ...]
    sources: tuple[SourceExcerpt, ...]
    token_count: int


@dataclass(frozen=True)
class Generation:
    text: str
    finish_reason: Literal["stop", "length"]
    completion_tokens: int | None


@dataclass(frozen=True)
class CitationReport:
    numbers: tuple[int, ...]
    invalid: tuple[str, ...]
    valid_count: int
    invalid_count: int


@dataclass(frozen=True)
class RagAnswer:
    text: str
    corpus_version: str
    sources: tuple[SourceExcerpt, ...]
    citations: CitationReport
    refused: bool
    input_tokens: int
    completion_tokens: int | None = None
    truncated: bool = False
