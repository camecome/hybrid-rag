import stat
from collections.abc import Iterator
from contextlib import contextmanager
from functools import partial
from pathlib import Path
from tempfile import TemporaryFile
from typing import BinaryIO
from zipfile import ZIP_DEFLATED, BadZipFile, ZipFile

from hybrid_rag.settings import Settings
from hybrid_rag.storage.files import save_upload, validate_filename
from hybrid_rag.storage.models import StoredDocument


@contextmanager
def pack_documents(paths: list[Path]) -> Iterator[BinaryIO]:
    with TemporaryFile() as stream:
        with ZipFile(stream, "w", compression=ZIP_DEFLATED) as archive:
            for path in paths:
                validate_filename(path.name)
                archive.write(path, path.name)
        stream.seek(0)
        yield stream


def save_archive(stream: BinaryIO, settings: Settings) -> list[StoredDocument]:
    try:
        with ZipFile(stream) as archive:
            members = archive.infolist()
            if not 0 < len(members) <= settings.max_evaluation_files:
                raise ValueError(f"Upload 1 to {settings.max_evaluation_files} documents.")
            if sum(item.file_size for item in members) > settings.max_evaluation_bytes:
                raise ValueError("The expanded evaluation corpus is too large.")
            if len({item.filename for item in members}) != len(members):
                raise ValueError("Duplicate document names in the archive.")
            for item in members:
                validate_filename(item.filename)
                if stat.S_ISLNK(item.external_attr >> 16) or item.flag_bits & 1:
                    raise ValueError("Symlinks and encrypted documents are not supported.")
                if item.file_size > settings.max_upload_bytes:
                    raise ValueError(f"Document is too large: {item.filename}")
            documents = []
            for item in members:
                with archive.open(item) as source:
                    documents.append(
                        save_upload(
                            settings.data_dir,
                            item.filename,
                            iter(partial(source.read, 1024 * 1024), b""),
                            settings.max_upload_bytes,
                        )
                    )
            return documents
    except (BadZipFile, NotImplementedError) as error:
        raise ValueError(
            "Upload a valid ZIP archive containing plain document filenames."
        ) from error
