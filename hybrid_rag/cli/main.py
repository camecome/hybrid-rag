import json
import sys
from importlib.metadata import version
from pathlib import Path

import fire
import structlog

from hybrid_rag.client.api import ApiClient, ApiError
from hybrid_rag.client.progress import progress_text
from hybrid_rag.evaluation.runner import evaluate
from hybrid_rag.index.retrieval import SearchMode
from hybrid_rag.ingest.python_docs import prepare_python_docs
from hybrid_rag.ingest.registry import LOADERS
from hybrid_rag.logging_config import configure_logging
from hybrid_rag.models import RagAnswer
from hybrid_rag.settings import Settings
from hybrid_rag.storage.models import IndexTask

logger = structlog.get_logger(__name__)


def show_version() -> str:
    """Show the installed hybrid-rag version."""
    return version("hybrid-rag")


def show_progress(task: IndexTask) -> None:
    print(f"{task.id}: {progress_text(task)}", file=sys.stderr, flush=True)


def document_paths(path: str) -> list[Path]:
    location = Path(path).expanduser()
    if location.is_file():
        return [location]
    if not location.is_dir():
        raise ValueError(f"Document path does not exist: {path}")
    paths = sorted(
        item for item in location.rglob("*") if item.is_file() and item.suffix.lower() in LOADERS
    )
    if not paths:
        raise ValueError("The folder contains no supported documents.")
    return paths


def format_answer(answer: RagAnswer) -> str:
    lines = [answer.text, f"\nCorpus version: {answer.corpus_version}"]
    if answer.truncated:
        lines.append("Warning: generation stopped at the output token limit.")
    if answer.citations.invalid:
        lines.append(f"Warning: invalid citations: {', '.join(answer.citations.invalid)}")
    if not answer.refused and not answer.citations.numbers:
        lines.append("Warning: the answer contains no valid citations.")
    for source in answer.sources:
        chunk = source.chunk
        label = f"[{source.number}] {chunk.source}"
        if chunk.heading:
            label += f" — {chunk.heading}"
        if chunk.page_start is not None:
            label += f" (pages {chunk.page_start}–{chunk.page_end})"
        if source.truncated:
            label += " [excerpt shortened]"
        lines.extend(["", label, f"Source ID: {source.source_id}", source.text])
    return "\n".join(lines)


class RagCLI:
    def __init__(self, client: ApiClient) -> None:
        self.client = client

    def version(self) -> str:
        return show_version()

    def index(self, path: str, wait: bool = False, timeout: float = 900) -> str:
        """Upload a file or folder; optionally wait for the indexing task."""
        location = Path(path).expanduser()
        task = self.client.index(document_paths(path), root=location if location.is_dir() else None)
        if wait:
            task = self.client.wait(task.id, timeout, on_progress=show_progress)
        return task.model_dump_json(indent=2)

    def index_python_docs(
        self,
        directory: str | None = None,
        archive: str | None = None,
        wait: bool = False,
        timeout: float = 7200,
    ) -> str:
        """Download all Python documentation sections and enqueue one indexing task."""
        folder = (
            Path(directory).expanduser()
            if directory is not None
            else Settings.from_env().data_dir / "python-docs"
        )
        paths = prepare_python_docs(folder, Path(archive).expanduser() if archive else None)
        task = self.client.index(paths)
        if wait:
            task = self.client.wait(task.id, timeout, on_progress=show_progress)
        return task.model_dump_json(indent=2)

    def status(self, task_id: str | None = None, wait: bool = False, timeout: float = 900) -> str:
        """Show a task or list recent tasks shared by all interfaces."""
        if task_id is None:
            if wait:
                raise ValueError("Specify a task ID to wait for.")
            return json.dumps([task.model_dump() for task in self.client.tasks()], indent=2)
        task = (
            self.client.wait(task_id, timeout, on_progress=show_progress)
            if wait
            else self.client.status(task_id)
        )
        return task.model_dump_json(indent=2)

    def ask(self, question: str, mode: SearchMode = "hybrid", version: str | None = None) -> str:
        """Ask an independent question and display the supplied source excerpts."""
        return format_answer(self.client.ask(question, mode, version))

    def source(self, source_id: str, version: str) -> str:
        """Read a source from the corpus version returned with an answer."""
        return self.client.source(source_id, version).model_dump_json(indent=2)

    def evaluate(
        self,
        dataset: str = "hybrid_rag/evaluation/datasets/python_docs.json",
        corpus: str = "data/evaluation/corpus",
        results: str = "data/evaluation/results",
        timeout: float = 7200,
    ) -> str:
        """Compare 128/256/480-token chunks with vector and hybrid Recall@5 over HTTP."""
        folder = evaluate(self.client, Path(dataset), Path(corpus), Path(results), timeout)
        return f"Results saved to: {folder}/"


def main() -> None:
    configure_logging()
    client = ApiClient()
    cli = RagCLI(client)
    try:
        fire.Fire(
            {
                "version": cli.version,
                "index": cli.index,
                "index-python-docs": cli.index_python_docs,
                "status": cli.status,
                "ask": cli.ask,
                "source": cli.source,
                "evaluate": cli.evaluate,
            }
        )
    except (ApiError, OSError, ValueError) as error:
        logger.error("cli_failed", error=str(error))
        raise SystemExit(1) from error
    finally:
        client.close()
