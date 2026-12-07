import os
import tempfile
from pathlib import Path

import structlog
from pydantic import ValidationError

from hybrid_rag.errors import IndexConsistencyError
from hybrid_rag.index.bm25 import BM25Data, BM25Index
from hybrid_rag.index.vector_store import VectorStore

logger = structlog.get_logger(__name__)


class CorpusVersions:
    def __init__(self, store: VectorStore) -> None:
        self.store = store
        self.cache_dir = store.config.bm25_cache_dir
        self._cached: BM25Index | None = None

    def prepare(self, version: str, expected_count: int | None = None) -> BM25Index:
        info, chunks = self.store.read_corpus(version)
        if expected_count is not None and info.chunk_count != expected_count:
            raise IndexConsistencyError("Some chunks of the new corpus are missing from Qdrant.")
        index = BM25Index.from_chunks(info, chunks)
        self._save(index)
        return index

    def publish(self, index: BM25Index) -> None:
        version = index.data.info.version
        if not self._path(version).is_file():
            raise IndexConsistencyError("Prepare the BM25 cache before publishing the corpus.")
        self.store.publish_version(version)
        self._cached = index

    def load(self, version: str) -> BM25Index:
        path = self._path(version)
        # Another thread may replace the cache between the version check and return.
        cached = self._cached
        if cached is not None and cached.data.info.version == version:
            return cached
        try:
            index = BM25Index(BM25Data.model_validate_json(path.read_bytes()))
            if index.data.info.version != version:
                raise IndexConsistencyError("The BM25 cache belongs to another corpus version.")
        except FileNotFoundError:
            logger.info("bm25_cache_rebuilding", corpus_version=version)
            index = self.prepare(version)
        except (ValidationError, IndexConsistencyError) as error:
            logger.warning("bm25_cache_invalid", corpus_version=version, error=str(error))
            index = self.prepare(version)
        except OSError as error:
            logger.error("bm25_cache_read_failed", corpus_version=version, error=str(error))
            raise IndexConsistencyError(f"Could not read the BM25 cache: {error}") from error
        self._cached = index
        return index

    def _path(self, version: str) -> Path:
        self.store.collection_name(version)
        return self.cache_dir / f"{version}.json"

    def _save(self, index: BM25Index) -> None:
        version = index.data.info.version
        path = self._path(version)
        temporary: Path | None = None
        try:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(
                mode="w", encoding="utf-8", dir=self.cache_dir, prefix=f".{version}.", delete=False
            ) as stream:
                temporary = Path(stream.name)
                stream.write(index.data.model_dump_json())
                stream.flush()
                os.fsync(stream.fileno())
            temporary.replace(path)
        except OSError as error:
            logger.error("bm25_cache_write_failed", corpus_version=version, error=str(error))
            raise IndexConsistencyError(f"Could not save the BM25 cache: {error}") from error
        finally:
            if temporary is not None:
                try:
                    temporary.unlink(missing_ok=True)
                except OSError as error:
                    logger.warning(
                        "bm25_cache_cleanup_failed", corpus_version=version, error=str(error)
                    )
