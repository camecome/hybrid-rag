import json
from collections.abc import Iterator
from pathlib import Path

import httpx
import pymupdf
import pytest
from qdrant_client import QdrantClient
from tokenizers import Tokenizer, models, pre_tokenizers, processors

from hybrid_rag.config import EmbeddingConfig, IndexConfig, RetrievalConfig
from hybrid_rag.index.embeddings import EmbeddingClient
from hybrid_rag.index.indexing import Indexer
from hybrid_rag.index.retrieval import Retriever
from hybrid_rag.index.vector_store import VectorStore
from hybrid_rag.index.versions import CorpusVersions
from hybrid_rag.models import Chunk


@pytest.fixture
def tokenizer() -> Tokenizer:
    vocabulary = ["[UNK]", "[CLS]", "[SEP]", "passage", ":"]
    vocabulary += [f"word{index}" for index in range(1000)]
    result = Tokenizer(
        models.WordLevel({word: index for index, word in enumerate(vocabulary)}, unk_token="[UNK]")
    )
    result.pre_tokenizer = pre_tokenizers.Whitespace()
    result.post_processor = processors.TemplateProcessing(
        single="[CLS] $A [SEP]", special_tokens=[("[CLS]", 1), ("[SEP]", 2)]
    )
    return result


@pytest.fixture
def pdf_path(tmp_path: Path) -> Path:
    path = tmp_path / "guide.pdf"
    with pymupdf.open() as document:
        for index in range(3):
            page = document.new_page()
            page.insert_text((72, 30), "Course notes", fontsize=14, fontname="hebo")
            if index != 1:
                page.insert_text(
                    (72, 100),
                    "First section" if index == 0 else "Second section",
                    fontsize=18,
                    fontname="hebo",
                )
            for row in range(5):
                page.insert_text(
                    (72, 150 + 20 * row),
                    f"Body text on page {index + 1}, line {row}, with useful information.",
                    fontsize=11,
                )
            page.insert_text((72, 810), f"Page {index + 1}", fontsize=9)
        document.save(path)
    return path


@pytest.fixture
def sample_chunks() -> list[Chunk]:
    documents = [
        ("python.md", "Python generators", "Generators yield items lazily."),
        ("numpy.md", "Array shapes", "numpy.reshape changes the shape of an array."),
        ("fastapi.md", "HTTP endpoints", "FastAPI creates HTTP endpoints with Python functions."),
    ]
    return [Chunk(source, text, 0, 0, len(text), heading) for source, heading, text in documents]


@pytest.fixture
def index_config(tmp_path: Path) -> IndexConfig:
    return IndexConfig(bm25_cache_dir=tmp_path / "bm25", batch_size=2)


@pytest.fixture
def qdrant() -> Iterator[QdrantClient]:
    client = QdrantClient(":memory:")
    yield client
    client.close()


@pytest.fixture
def vector_store(qdrant: QdrantClient, index_config: IndexConfig) -> VectorStore:
    return VectorStore(index_config, qdrant)


@pytest.fixture
def embedding_requests() -> list[httpx.Request]:
    return []


@pytest.fixture
def embedding_http(embedding_requests: list[httpx.Request]) -> Iterator[httpx.Client]:
    def respond(request: httpx.Request) -> httpx.Response:
        embedding_requests.append(request)
        texts = json.loads(request.content)["input"]
        vectors = []
        for index, text in enumerate(texts):
            if "numpy" in text.lower():
                vector = [0.0, 1.0, 0.0]
            elif "fastapi" in text.lower():
                vector = [0.0, 0.0, 1.0]
            else:
                vector = [1.0, 0.0, 0.0]
            vectors.append({"index": index, "embedding": vector})
        return httpx.Response(200, json={"data": vectors})

    with httpx.Client(transport=httpx.MockTransport(respond)) as client:
        yield client


@pytest.fixture
def embeddings(embedding_http: httpx.Client) -> EmbeddingClient:
    config = EmbeddingConfig(base_url="http://embedding.test/v1", dimensions=3)
    return EmbeddingClient(config, embedding_http)


@pytest.fixture
def versions(vector_store: VectorStore) -> CorpusVersions:
    return CorpusVersions(vector_store)


@pytest.fixture
def indexer(embeddings: EmbeddingClient, versions: CorpusVersions) -> Indexer:
    return Indexer(embeddings, versions)


@pytest.fixture
def retriever(embeddings: EmbeddingClient, versions: CorpusVersions) -> Retriever:
    return Retriever(embeddings, versions, RetrievalConfig(candidates=3, top_k=2))
