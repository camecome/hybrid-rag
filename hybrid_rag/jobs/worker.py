import fcntl
import signal
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from threading import Event
from types import FrameType

import fire
import structlog
from tokenizers import Tokenizer

from hybrid_rag.errors import IndexConsistencyError, VectorStoreError
from hybrid_rag.index.embeddings import EmbeddingClient
from hybrid_rag.index.indexing import Indexer
from hybrid_rag.index.vector_store import VectorStore
from hybrid_rag.index.versions import CorpusVersions
from hybrid_rag.jobs.indexing import IndexJobs
from hybrid_rag.logging_config import configure_logging
from hybrid_rag.settings import Settings
from hybrid_rag.storage.database import Database

logger = structlog.get_logger(__name__)


@contextmanager
def worker_lock(data_dir: Path) -> Iterator[None]:
    data_dir.mkdir(parents=True, exist_ok=True)
    with (data_dir / "worker.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError("Another indexing worker is already running.") from error
        try:
            yield
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)


def worker_running(data_dir: Path) -> bool:
    try:
        with worker_lock(data_dir):
            return False
    except RuntimeError:
        return True


def run(once: bool = False, healthcheck: bool = False) -> None:
    """Run the persistent indexing queue in a separate process."""
    configure_logging()
    settings = Settings.from_env()
    if healthcheck:
        if not worker_running(settings.data_dir):
            raise RuntimeError("The indexing worker is not running.")
        return
    stop = Event()

    def request_stop(signum: int, frame: FrameType | None) -> None:
        stop.set()

    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)
    with worker_lock(settings.data_dir):
        database = Database(settings.data_dir / "state.sqlite3")
        store = VectorStore(settings.index)
        embeddings = EmbeddingClient(settings.embeddings)
        try:
            jobs = IndexJobs(
                settings,
                database,
                Indexer(embeddings, CorpusVersions(store)),
                Tokenizer.from_pretrained(settings.chunking.tokenizer_name),
            )
            logger.info("worker_started")
            while not stop.is_set():
                try:
                    worked = jobs.run_once()
                except (VectorStoreError, IndexConsistencyError, OSError, sqlite3.Error):
                    logger.exception("worker_iteration_failed")
                    if once:
                        raise
                    worked = False
                if once:
                    break
                if not worked:
                    stop.wait(settings.poll_seconds)
        finally:
            embeddings.close()
            store.close()
            logger.info("worker_stopped")


def main() -> None:
    fire.Fire(run)
