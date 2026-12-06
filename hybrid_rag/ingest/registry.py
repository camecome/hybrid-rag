from collections.abc import Callable, Iterator
from pathlib import Path

import structlog

from hybrid_rag.errors import DocumentReadError, EmptyDocumentError, UnsupportedDocumentError
from hybrid_rag.ingest.loaders.docx import load_docx
from hybrid_rag.ingest.loaders.html import load_html
from hybrid_rag.ingest.loaders.markdown import load_markdown
from hybrid_rag.ingest.loaders.pdf import load_pdf
from hybrid_rag.ingest.loaders.text import load_text
from hybrid_rag.models import Section

logger = structlog.get_logger(__name__)

LOADERS: dict[str, Callable[[Path], Iterator[Section]]] = {
    ".pdf": load_pdf,
    ".md": load_markdown,
    ".markdown": load_markdown,
    ".txt": load_text,
    ".docx": load_docx,
    ".html": load_html,
    ".htm": load_html,
}


def load_document(path: Path) -> Iterator[Section]:
    """Ошибки чтения и пустого текста возникают при переборе генератора."""
    logger.info("document_loading_started", file=str(path))
    count = 0
    try:
        loader = LOADERS.get(path.suffix.lower())
        if loader is None:
            extension = path.suffix or "(без расширения)"
            raise UnsupportedDocumentError(f"Формат «{extension}» не поддержан.")
        for section in loader(path):
            if section.text.strip():
                count += 1
                yield section
        if not count:
            raise EmptyDocumentError(
                f"В файле «{path.name}» не найден текст. "
                "Пустые файлы и сканы без OCR не поддержаны."
            )
    except DocumentReadError as error:
        logger.error("document_read_failed", file=str(path), error=str(error))
        raise
    except (OSError, UnicodeError) as error:
        logger.error("document_read_failed", file=str(path), error=str(error))
        raise DocumentReadError(f"Не удалось прочитать «{path.name}»: {error}") from error
    logger.info("document_loaded", file=str(path), section_count=count)
