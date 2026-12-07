from collections.abc import Callable, Iterator
from dataclasses import replace

import structlog
from tokenizers import Tokenizer

from hybrid_rag.config import ChunkingConfig
from hybrid_rag.errors import IndexConsistencyError, IndexNotReadyError
from hybrid_rag.evaluation.provenance import code_version
from hybrid_rag.index.indexing import Indexer, IndexStage
from hybrid_rag.ingest.pipeline import ingest_document
from hybrid_rag.models import Chunk
from hybrid_rag.settings import Settings
from hybrid_rag.storage.database import Database
from hybrid_rag.storage.models import IndexBuild, IndexProgress, StoredDocument

logger = structlog.get_logger(__name__)


class IndexJobs:
    def __init__(
        self, settings: Settings, database: Database, indexer: Indexer, tokenizer: Tokenizer
    ) -> None:
        self.settings = settings
        self.database = database
        self.indexer = indexer
        self.tokenizer = tokenizer
        self.code = code_version()

    def current_version(self) -> str | None:
        try:
            return self.indexer.versions.store.current_version()
        except IndexNotReadyError:
            return None

    def recover(
        self, error: str = "Indexing was interrupted. Upload the files again to retry."
    ) -> None:
        tasks = self.database.unfinished()
        if not tasks:
            return
        current = self.current_version()
        for task in tasks:
            # The alias is authoritative if the worker died after publication but before SQL commit.
            if task.evaluation is None and current is not None and current == task.target_version:
                info, _ = self.indexer.versions.store.read_corpus(current)
                self.database.succeed(task.id, current, info.chunk_count)
                logger.info("index_task_recovered", task_id=task.id, corpus_version=current)
            else:
                self.database.fail(task.id, task.error or error)
                logger.warning("index_task_interrupted", task_id=task.id, error=error)

    def chunks(
        self,
        documents: list[StoredDocument],
        config: ChunkingConfig | None = None,
        on_document: Callable[[int, str | None], None] | None = None,
    ) -> Iterator[Chunk]:
        for index, document in enumerate(documents):
            if on_document is not None:
                on_document(index, document.name)
            path = self.settings.data_dir / document.path
            for chunk in ingest_document(path, self.tokenizer, config or self.settings.chunking):
                yield replace(chunk, source=document.name)
        if on_document is not None:
            on_document(len(documents), None)

    def run_once(self) -> bool:
        self.recover()
        task = self.database.claim()
        if task is None:
            return False
        logger.info("index_task_started", task_id=task.id)
        try:
            current = self.current_version() if task.evaluation is None else None
            documents = self.database.documents(current) if current else []
            if current and not documents:
                raise IndexConsistencyError(
                    "The active corpus has no document manifest in SQLite. "
                    "Use a separate RAG_COLLECTION_PREFIX for this service."
                )
            merged = {document.name: document for document in documents}
            merged.update({document.name: document for document in self.database.uploads(task.id)})
            documents = sorted(merged.values(), key=lambda document: document.name)
            progress = IndexProgress(stage="indexing", documents_total=len(documents))

            def document_progress(processed: int, name: str | None) -> None:
                progress.documents_processed = processed
                progress.current_document = name
                self.database.update_progress(task.id, progress)

            def index_progress(stage: IndexStage, count: int) -> None:
                progress.stage = stage
                progress.chunks_indexed = count
                self.database.update_progress(task.id, progress)

            assert task.target_version is not None
            self.database.save_manifest(task.target_version, documents)
            config = self.settings.chunking
            if task.evaluation is not None:
                config = replace(
                    config,
                    max_tokens=task.evaluation.chunk_tokens,
                    overlap_tokens=task.evaluation.overlap_tokens,
                )
            self.database.save_build(
                task.target_version, IndexBuild(chunking=config, code=self.code)
            )
            info = self.indexer.index_chunks(
                self.chunks(documents, config, document_progress),
                version=task.target_version,
                activate=task.evaluation is None,
                on_progress=index_progress,
            )
            self.database.succeed(task.id, info.version, info.chunk_count)
            logger.info("index_task_succeeded", task_id=task.id, corpus_version=info.version)
        except Exception as error:
            # A task boundary records unexpected failures as well as document/service errors.
            logger.exception("index_task_failed", task_id=task.id)
            self.database.record_error(task.id, str(error))
            self.recover(str(error))
        return True
