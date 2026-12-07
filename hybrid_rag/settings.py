import os
from dataclasses import dataclass, field
from pathlib import Path

from hybrid_rag.config import ChunkingConfig, EmbeddingConfig, IndexConfig, QwenConfig


@dataclass(frozen=True)
class Settings:
    data_dir: Path = Path("data/service")
    chunking: ChunkingConfig = field(default_factory=ChunkingConfig)
    embeddings: EmbeddingConfig = field(default_factory=EmbeddingConfig)
    index: IndexConfig = field(default_factory=IndexConfig)
    qwen: QwenConfig = field(default_factory=QwenConfig)
    max_upload_bytes: int = 20 * 1024 * 1024
    max_upload_files: int = 0  # Zero disables the file-count limit.
    max_evaluation_files: int = 1000
    max_evaluation_bytes: int = 100 * 1024 * 1024
    poll_seconds: float = 1.0

    def __post_init__(self) -> None:
        if (
            min(
                self.max_upload_bytes,
                self.max_evaluation_files,
                self.max_evaluation_bytes,
                self.poll_seconds,
            )
            <= 0
        ):
            raise ValueError("Upload limits and the worker polling interval must be positive.")
        if self.max_upload_files < 0:
            raise ValueError("The file-count limit cannot be negative; use 0 for no limit.")

    @classmethod
    def from_env(cls) -> "Settings":
        data_dir = Path(os.getenv("RAG_DATA_DIR", "data/service"))
        prefix = os.getenv("RAG_COLLECTION_PREFIX", "hybrid_rag")
        return cls(
            data_dir=data_dir,
            chunking=ChunkingConfig(
                max_tokens=int(os.getenv("RAG_CHUNK_TOKENS", "400")),
                overlap_tokens=int(os.getenv("RAG_OVERLAP_TOKENS", "50")),
            ),
            embeddings=EmbeddingConfig(
                base_url=os.getenv("E5_BASE_URL", "http://localhost:8001/v1"),
                api_key=os.getenv("E5_API_KEY", "local"),
            ),
            index=IndexConfig(
                qdrant_url=os.getenv("QDRANT_URL", "http://localhost:6333"),
                qdrant_api_key=os.getenv("QDRANT_API_KEY"),
                collection_prefix=prefix,
                active_alias=f"{prefix}_current",
                bm25_cache_dir=data_dir / "bm25",
            ),
            qwen=QwenConfig(
                base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1"),
                model=os.getenv("QWEN_MODEL", "hybrid-rag-qwen:1.5b"),
                tokenizer_name=os.getenv("QWEN_TOKENIZER", "Qwen/Qwen2.5-1.5B-Instruct"),
                context_window=int(os.getenv("QWEN_CONTEXT_WINDOW", "8192")),
                max_answer_tokens=int(os.getenv("QWEN_MAX_ANSWER_TOKENS", "512")),
            ),
            max_upload_bytes=int(os.getenv("RAG_MAX_UPLOAD_BYTES", str(20 * 1024 * 1024))),
            max_upload_files=int(os.getenv("RAG_MAX_UPLOAD_FILES", "0")),
        )
