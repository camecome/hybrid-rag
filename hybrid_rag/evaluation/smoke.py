"""Exercise real services with synthetic documents; this is not a Recall@5 benchmark."""

import json
from dataclasses import asdict, replace
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from time import perf_counter
from uuid import uuid4

import fire
import httpx
import pymupdf
import structlog
from docx import Document
from tokenizers import Tokenizer

from hybrid_rag.config import ChunkingConfig, EmbeddingConfig, IndexConfig, QwenConfig
from hybrid_rag.index.embeddings import EmbeddingClient
from hybrid_rag.index.indexing import Indexer
from hybrid_rag.index.retrieval import Retriever
from hybrid_rag.index.vector_store import VectorStore
from hybrid_rag.index.versions import CorpusVersions
from hybrid_rag.ingest.pipeline import ingest_document
from hybrid_rag.logging_config import configure_logging
from hybrid_rag.rag.context import ContextBuilder
from hybrid_rag.rag.llm import QwenClient
from hybrid_rag.rag.pipeline import RagService

logger = structlog.get_logger(__name__)


def create_documents(folder: Path) -> list[Path]:
    folder.mkdir(parents=True, exist_ok=True)
    markdown = folder / "aurora.md"
    markdown.write_text(
        "# Aurora project\nAurora project documents are retained for 17 days.\n",
        encoding="utf-8",
    )
    docx = folder / "granite.docx"
    document = Document()
    document.add_heading("Granite support", 1)
    document.add_paragraph(
        "The Granite support ticket code is GR-42. Support is available from 10:00 to 18:00."
    )
    document.save(str(docx))
    pdf = folder / "orion.pdf"
    with pymupdf.open() as document_pdf:
        page = document_pdf.new_page()
        page.insert_text((72, 72), "Orion backup service", fontsize=18, fontname="hebo")
        page.insert_text(
            (72, 110),
            "Orion backups are kept for 23 days. The service uses port 7432.",
            fontsize=11,
        )
        document_pdf.save(pdf)
    return [markdown, docx, pdf]


def run(
    output: str = "data/live-smoke.json",
    model: str | None = None,
    tokenizer: str | None = None,
) -> str:
    """Check E5, Qdrant, and Ollama over HTTP and save answers and run settings."""
    configure_logging()
    report_path = Path(output)
    folder = report_path.parent / f"smoke-{uuid4().hex[:8]}"
    paths = create_documents(folder)
    chunking = ChunkingConfig()
    e5_tokenizer = Tokenizer.from_pretrained(chunking.tokenizer_name)
    chunks = [chunk for path in paths for chunk in ingest_document(path, e5_tokenizer, chunking)]
    name = folder.name.replace("-", "_")
    config = IndexConfig(
        collection_prefix=name, active_alias=f"{name}_current", bm25_cache_dir=folder / "bm25"
    )
    store = VectorStore(config)
    embeddings = EmbeddingClient()
    qwen_config = QwenConfig()
    qwen_config = replace(
        qwen_config,
        model=model if model is not None else qwen_config.model,
        tokenizer_name=tokenizer if tokenizer is not None else qwen_config.tokenizer_name,
    )
    llm = QwenClient(qwen_config)
    questions = [
        ("How many days are Aurora project documents retained?", "17", "aurora.md"),
        ("What is the Granite support ticket code?", "GR-42", "granite.docx"),
        ("How many days are Orion backups kept?", "23", "orion.pdf"),
        ("What is the Aurora project administrator password?", None, None),
        ("What is the Granite support phone number?", None, None),
    ]
    results: list[dict[str, object]] = []
    try:
        versions = CorpusVersions(store)
        corpus = Indexer(embeddings, versions).index_chunks(chunks)
        rag = RagService(
            Retriever(embeddings, versions),
            ContextBuilder(Tokenizer.from_pretrained(qwen_config.tokenizer_name), qwen_config),
            llm,
        )
        for question, expected, source in questions:
            started = perf_counter()
            answer = rag.ask(question)
            cited_files = {
                Path(item.chunk.source).name
                for item in answer.sources
                if item.number in answer.citations.numbers
            }
            passed = (
                answer.refused
                if expected is None
                else (
                    not answer.refused
                    and expected.casefold() in answer.text.casefold()
                    and source in cited_files
                    and not answer.citations.invalid
                )
            )
            results.append(
                {
                    "question": question,
                    "expected_fragment": expected,
                    "expected_file": source,
                    "passed": passed,
                    "duration_ms": round((perf_counter() - started) * 1000, 2),
                    "answer": asdict(answer),
                }
            )
        empty_answer = rag.ask("nonexistenttermtest", mode="bm25")
        with httpx.Client(timeout=10) as http:
            qdrant_response = http.get(config.qdrant_url)
            qdrant_response.raise_for_status()
            ollama_response = http.get(qwen_config.base_url.removesuffix("/v1") + "/api/version")
            ollama_response.raise_for_status()
        no_sources_refused = empty_answer.refused and empty_answer.input_tokens == 0
        passed_count = sum(bool(item["passed"]) for item in results)
        report = {
            "created_at": datetime.now(UTC).isoformat(),
            "dataset": "synthetic smoke documents, not a retrieval benchmark",
            "corpus": asdict(corpus),
            "chunking": asdict(chunking),
            "embedding_model": EmbeddingConfig().model,
            "qwen_model": qwen_config.model,
            "qwen_tokenizer": qwen_config.tokenizer_name,
            "context_window": qwen_config.context_window,
            "max_answer_tokens": qwen_config.max_answer_tokens,
            "qdrant": qdrant_response.json(),
            "ollama": ollama_response.json(),
            "packages": {
                name: version(name) for name in ("torch", "transformers", "qdrant-client")
            },
            "passed": passed_count,
            "total": len(results),
            "no_sources_refused": no_sources_refused,
            "all_passed": passed_count == len(results) and no_sources_refused,
            "results": results,
        }
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        logger.info(
            "live_smoke_completed",
            passed=report["passed"],
            total=len(results),
            report=str(report_path),
        )
        if not report["all_passed"]:
            raise RuntimeError(
                f"Проверка RAG не пройдена: {passed_count}/{len(results)} ответов, "
                f"отказ без источников: {no_sources_refused}. Подробности: {report_path}"
            )
        return str(report_path)
    finally:
        llm.close()
        embeddings.close()
        store.close()


if __name__ == "__main__":
    fire.Fire(run)
