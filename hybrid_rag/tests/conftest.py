import json
from collections.abc import Iterator
from pathlib import Path
from zipfile import ZipFile

import httpx
import pymupdf
import pytest
from fastapi.testclient import TestClient
from qdrant_client import QdrantClient
from tokenizers import Tokenizer, models, pre_tokenizers, processors

from hybrid_rag.api.app import create_app
from hybrid_rag.client.api import ApiClient
from hybrid_rag.config import EmbeddingConfig, IndexConfig, QwenConfig, RetrievalConfig
from hybrid_rag.index.embeddings import EmbeddingClient
from hybrid_rag.index.indexing import Indexer
from hybrid_rag.index.retrieval import Retriever
from hybrid_rag.index.vector_store import VectorStore
from hybrid_rag.index.versions import CorpusVersions
from hybrid_rag.models import ChatMessage, Chunk, SearchHit
from hybrid_rag.rag.context import ContextBuilder
from hybrid_rag.rag.llm import QwenClient
from hybrid_rag.rag.pipeline import RagService
from hybrid_rag.rag.prompt import ollama_template, render_chatml
from hybrid_rag.settings import Settings


@pytest.fixture
def python_docs_archive(tmp_path: Path) -> Path:
    archive_path = tmp_path / "python-docs.zip"
    article = (
        "<title>Guide — Python 3.15.2 documentation</title><nav>Navigation</nav>"
        '<main role="main"><h1>Python<a class="headerlink">¶</a></h1>'
        "<p>Python documentation: café.</p><pre>x = 1</pre></main><footer>Footer</footer>"
    )
    with ZipFile(archive_path, "w") as archive:
        for name in (
            "tutorial/guide.html",
            "c-api/guide.html",
            "whatsnew/3.15.html",
            "extending/guide.html",
            "glossary.html",
            "library/index.html",
            "genindex-A.html",
            "search.html",
            "contents.html",
        ):
            archive.writestr("python-docs/" + name, article)
        archive.writestr("python-docs/library/redirect.html", '<meta http-equiv="REFRESH">')
        archive.writestr(
            "python-docs/library/empty.html",
            '<title>Python 3.15.2 documentation</title><main role="main"><script>x</script></main>',
        )
        archive.writestr("python-docs/_static/extra.html", "Not a documentation article.")
    return archive_path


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


@pytest.fixture
def qwen_tokenizer() -> Tokenizer:
    alphabet = ["[UNK]", *sorted(pre_tokenizers.ByteLevel.alphabet())]
    tokenizer = Tokenizer(
        models.BPE({token: i for i, token in enumerate(alphabet)}, [], unk_token="[UNK]")
    )
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.add_special_tokens(["<|im_start|>", "<|im_end|>"])
    return tokenizer


@pytest.fixture
def qwen_config() -> QwenConfig:
    return QwenConfig(base_url="http://ollama.test/v1", max_answer_tokens=64)


@pytest.fixture
def context(qwen_tokenizer: Tokenizer, qwen_config: QwenConfig) -> ContextBuilder:
    return ContextBuilder(qwen_tokenizer, qwen_config)


@pytest.fixture
def search_hits(sample_chunks: list[Chunk]) -> list[SearchHit]:
    return [SearchHit(f"source-{i}", chunk, 1 / i) for i, chunk in enumerate(sample_chunks, 1)]


@pytest.fixture
def qwen_requests() -> list[httpx.Request]:
    return []


@pytest.fixture
def qwen_reply() -> dict[str, str]:
    return {
        "content": "Для изменения формы массива используется numpy.reshape [1].",
        "finish_reason": "stop",
    }


@pytest.fixture
def qwen_http(
    qwen_requests: list[httpx.Request],
    qwen_reply: dict[str, str],
    qwen_tokenizer: Tokenizer,
) -> Iterator[httpx.Client]:
    def respond(request: httpx.Request) -> httpx.Response:
        qwen_requests.append(request)
        if request.url.path == "/api/show":
            return httpx.Response(
                200,
                json={
                    "template": ollama_template(),
                    "parameters": "num_ctx 8192",
                    "model_info": {"general.architecture": "qwen2", "qwen2.context_length": 32768},
                },
            )
        body = json.loads(request.content)
        messages = (
            ChatMessage("system", body["messages"][0]["content"]),
            ChatMessage("user", body["messages"][1]["content"]),
        )
        tokens = len(qwen_tokenizer.encode(render_chatml(messages), add_special_tokens=False).ids)
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": qwen_reply["content"]},
                        "finish_reason": qwen_reply["finish_reason"],
                    }
                ],
                "usage": {"prompt_tokens": tokens, "completion_tokens": 12},
            },
        )

    with httpx.Client(transport=httpx.MockTransport(respond)) as client:
        yield client


@pytest.fixture
def qwen(qwen_http: httpx.Client, qwen_config: QwenConfig) -> QwenClient:
    return QwenClient(qwen_config, qwen_http)


@pytest.fixture
def rag(retriever: Retriever, context: ContextBuilder, qwen: QwenClient) -> RagService:
    return RagService(retriever, context, qwen)


@pytest.fixture
def client(tmp_path: Path, rag: RagService) -> Iterator[ApiClient]:
    with TestClient(create_app(Settings(data_dir=tmp_path / "state"), rag)) as http:

        def respond(request: httpx.Request) -> httpx.Response:
            response = http.request(
                request.method,
                str(request.url),
                content=request.content,
                headers=dict(request.headers),
            )
            return httpx.Response(response.status_code, content=response.content)

        with httpx.Client(transport=httpx.MockTransport(respond)) as session:
            client = ApiClient("http://testserver", session)
            yield client
            client.close()
            assert not session.is_closed
