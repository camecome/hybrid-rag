from collections.abc import Iterator
from pathlib import Path
from time import perf_counter

import structlog
from tokenizers import Tokenizer

from hybrid_rag.config import ChunkingConfig
from hybrid_rag.ingest.chunking import chunk_sections
from hybrid_rag.ingest.registry import load_document
from hybrid_rag.models import Chunk

logger = structlog.get_logger(__name__)


def ingest_document(
    path: Path,
    tokenizer: Tokenizer,
    config: ChunkingConfig | None = None,
) -> Iterator[Chunk]:
    started = perf_counter()
    count = 0
    for chunk in chunk_sections(load_document(path), tokenizer, config):
        count += 1
        yield chunk
    logger.info(
        "document_chunked",
        file=str(path),
        chunk_count=count,
        duration_ms=round((perf_counter() - started) * 1000, 2),
    )
