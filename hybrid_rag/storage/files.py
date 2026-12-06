import hashlib
import os
import tempfile
from collections.abc import Iterable
from pathlib import Path

from hybrid_rag.ingest.registry import LOADERS
from hybrid_rag.storage.models import StoredDocument


def validate_filename(name: str) -> None:
    if (
        not name
        or len(name) > 200
        or name in {".", ".."}
        or any(character in name for character in ("/", "\\", "\x00", "\r", "\n"))
    ):
        raise ValueError("Use a plain filename without directory components.")
    if Path(name).suffix.lower() not in LOADERS:
        raise ValueError(f"Unsupported document type: {Path(name).suffix}")


def save_upload(
    data_dir: Path, name: str, blocks: Iterable[bytes], max_bytes: int
) -> StoredDocument:
    validate_filename(name)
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
