from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, field_validator

from hybrid_rag.config import RetrievalConfig
from hybrid_rag.evaluation.provenance import CodeVersion
from hybrid_rag.index.retrieval import SearchMode
from hybrid_rag.models import Chunk, CorpusInfo
from hybrid_rag.storage.models import EvaluationOptions, IndexBuild

Version = Annotated[str, Field(pattern=r"^[0-9a-f]{32}$")]


class QuestionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    query: str = Field(min_length=1, max_length=32000)
    mode: SearchMode = "hybrid"
    version: Version | None = None

    @field_validator("query")
    @classmethod
    def nonblank(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("The question must contain text.")
        return value


class SourceResponse(BaseModel):
    source_id: str
    corpus_version: str
    chunk: Chunk


class DocumentHash(BaseModel):
    name: str
    sha256: str


class EvaluationIndex(BaseModel):
    corpus: CorpusInfo
    chunking: EvaluationOptions
    retrieval: RetrievalConfig
    documents: list[DocumentHash]
    code: CodeVersion
    build: IndexBuild
