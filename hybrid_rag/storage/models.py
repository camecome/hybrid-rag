from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from hybrid_rag.config import ChunkingConfig
from hybrid_rag.evaluation.provenance import CodeVersion


class IndexBuild(BaseModel):
    chunking: ChunkingConfig
    code: CodeVersion


class EvaluationOptions(BaseModel):
    model_config = ConfigDict(extra="forbid")
    chunk_tokens: int = Field(ge=16, le=512)
    overlap_tokens: int = Field(ge=0)

    @model_validator(mode="after")
    def valid_overlap(self) -> "EvaluationOptions":
        if self.overlap_tokens >= self.chunk_tokens:
            raise ValueError("Overlap must be smaller than the chunk size.")
        return self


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
    evaluation: EvaluationOptions | None = None
