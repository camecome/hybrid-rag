"""Download and prepare the complete Python documentation for ordinary indexing."""

import tempfile
from pathlib import Path
from zipfile import BadZipFile, ZipFile

import httpx
import structlog

from hybrid_rag.evaluation.corpus import ARCHIVE_URL, load_corpus, prepare_corpus, sha256

logger = structlog.get_logger(__name__)


def download_archive(target: Path) -> None:
    """Publish the cached ZIP only after a complete, validated download."""
    target.parent.mkdir(parents=True, exist_ok=True)
    logger.info("python_docs_download_started", url=ARCHIVE_URL)
    with tempfile.NamedTemporaryFile(dir=target.parent, suffix=".part", delete=False) as stream:
        temporary = Path(stream.name)
        try:
            with httpx.stream(
                "GET", ARCHIVE_URL, follow_redirects=True, timeout=httpx.Timeout(120, connect=10)
            ) as response:
                response.raise_for_status()
                for block in response.iter_bytes():
                    stream.write(block)
            stream.flush()
            with ZipFile(temporary) as archive:
                if archive.testzip() is not None:
                    raise ValueError("The downloaded Python documentation ZIP is corrupted.")
            temporary.replace(target)
        except (httpx.HTTPError, BadZipFile) as error:
            raise ValueError(f"Could not download the Python documentation: {error}") from error
        finally:
            temporary.unlink(missing_ok=True)
    logger.info("python_docs_download_completed", archive=str(target))


def prepare_python_docs(directory: Path, archive: Path | None = None) -> list[Path]:
    """Return verified document paths, reusing an unchanged archive and corpus."""
    directory.mkdir(parents=True, exist_ok=True)
    if archive is None:
        archive = directory / "python-docs.zip"
        if not archive.exists():
            download_archive(archive)
    corpus = directory / "corpus"
    if not corpus.exists():
        logger.info("python_docs_preparation_started", archive=str(archive))
        try:
            prepare_corpus(str(archive), str(corpus), all_sections=True)
        except BadZipFile as error:
            raise ValueError(f"Invalid Python documentation archive: {archive}") from error
    manifest = load_corpus(corpus)
    if manifest.scope != "all":
        raise ValueError("The cached corpus is not complete. Choose another --directory.")
    if manifest.archive_sha256 != sha256(archive):
        raise ValueError("The documentation archive changed. Choose another --directory.")
    logger.info(
        "python_docs_prepared",
        directory=str(corpus / "documents"),
        documents=len(manifest.documents),
        python_version=manifest.python_version,
    )
    return [corpus / "documents" / document.name for document in manifest.documents]
