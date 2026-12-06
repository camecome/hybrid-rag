from typing import Literal

from pydantic import BaseModel


class StoredDocument(BaseModel):
    name: str
    sha256: str
    path: str


class IndexTask(BaseModel):
    id: str
    status: Literal["queued", "running", "succeeded", "failed"]
    files: list[str]
    created_at: str
    updated_at: str
    target_version: str | None = None
    corpus_version: str | None = None
    chunk_count: int | None = None
    error: str | None = None
