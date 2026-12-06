import json
import logging
from pathlib import Path

import pytest
import structlog
from structlog.testing import capture_logs
from tokenizers import Tokenizer

from hybrid_rag.config import ChunkingConfig
from hybrid_rag.ingest.chunking import format_passage
from hybrid_rag.ingest.pipeline import ingest_document
from hybrid_rag.ingest.registry import load_document
from hybrid_rag.logging_config import configure_logging


def test_pdf_to_chunks_keeps_source_pages_and_headings(
    pdf_path: Path, tokenizer: Tokenizer
) -> None:
    sections = list(load_document(pdf_path))
    with capture_logs() as logs:
        chunks = list(ingest_document(pdf_path, tokenizer, ChunkingConfig(24, 3)))
    assert len(chunks) > len(sections)
    for chunk in chunks:
        section = sections[chunk.section_index]
        assert chunk.source == str(pdf_path)
        assert chunk.heading == section.heading
        assert chunk.text == section.text[chunk.start_char : chunk.end_char]
        assert chunk.page_start in {1, 2, 3}
        assert chunk.page_end in {1, 2, 3}
        assert len(tokenizer.encode(format_passage(chunk.text, chunk.heading)).ids) <= 24
    assert logs[-1]["event"] == "document_chunked"
    assert logs[-1]["chunk_count"] == len(chunks)
    assert logs[-1]["duration_ms"] >= 0


def test_loading_is_lazy(tmp_path: Path, tokenizer: Tokenizer) -> None:
    path = tmp_path / "notes.md"
    chunks = ingest_document(path, tokenizer)
    path.write_text("# Heading\nword0 word1", encoding="utf-8")
    (chunk,) = chunks
    assert chunk.heading == "Heading"


def test_ingest_json_logs_go_to_stdout(
    tmp_path: Path, tokenizer: Tokenizer, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "notes.txt"
    path.write_text("word0 word1", encoding="utf-8")
    previous_config = structlog.get_config()
    root = logging.getLogger()
    previous_handlers, previous_level = root.handlers[:], root.level
    library_loggers = [
        logging.getLogger(name)
        for name in ("huggingface_hub", "transformers", "uvicorn", "uvicorn.error")
    ]
    previous_library_settings = [
        (logger.handlers[:], logger.propagate) for logger in library_loggers
    ]
    try:
        configure_logging()
        list(ingest_document(path, tokenizer))
        output = capsys.readouterr()
        records = [json.loads(line) for line in output.out.splitlines()]
        assert output.err == ""
        assert [record["event"] for record in records] == [
            "document_loading_started",
            "document_loaded",
            "document_chunked",
        ]
        assert all(record["level"] == "info" for record in records)
        assert all(record["timestamp"] for record in records)
        logging.getLogger("huggingface_hub").warning("Model warning")
        output = capsys.readouterr()
        assert output.err == ""
        assert json.loads(output.out)["event"] == "Model warning"
    finally:
        structlog.configure(**previous_config)
        root.handlers = previous_handlers
        root.setLevel(previous_level)
        for logger, (handlers, propagate) in zip(
            library_loggers, previous_library_settings, strict=True
        ):
            logger.handlers = handlers
            logger.propagate = propagate
