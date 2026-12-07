import hashlib
import os
import tempfile
from collections.abc import Iterable
from pathlib import Path

from hybrid_rag.ingest.registry import LOADERS
from hybrid_rag.storage.models import StoredDocument


def validate_document_name(name: str) -> None:
    if (
        not name
        or len(name) > 200
        or any(part in {"", ".", ".."} for part in name.split("/"))
        or any(character in name for character in ("\\", "\x00", "\r", "\n", ":"))
    ):
        raise ValueError("Use a filename or a relative path without empty, '.' or '..' components.")
    if Path(name).suffix.lower() not in LOADERS:
        raise ValueError(f"Unsupported document type: {Path(name).suffix}")


def validate_filename(name: str) -> None:
    validate_document_name(name)
    if "/" in name:
        raise ValueError("Use a plain filename without directory components.")


def save_upload(
    data_dir: Path, name: str, blocks: Iterable[bytes], max_bytes: int
) -> StoredDocument:
    validate_document_name(name)
    folder = data_dir / "uploads"
    folder.mkdir(parents=True, exist_ok=True)
    digest, size = hashlib.sha256(), 0
    descriptor, temporary = tempfile.mkstemp(dir=folder)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            for block in blocks:
                size += len(block)
                if size > max_bytes:
                    raise ValueError(f"File {name} exceeds the {max_bytes}-byte limit.")
                digest.update(block)
                stream.write(block)
            if not size:
                raise ValueError(f"File {name} is empty.")
        target = folder / f"{digest.hexdigest()}{Path(name).suffix.lower()}"
        os.replace(temporary, target)
        return StoredDocument(
            name=name, sha256=digest.hexdigest(), path=str(target.relative_to(data_dir))
        )
    finally:
        Path(temporary).unlink(missing_ok=True)
