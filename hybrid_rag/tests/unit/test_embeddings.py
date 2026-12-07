import json
from collections.abc import Callable

import httpx
import pytest
from structlog.testing import capture_logs

from hybrid_rag.config import EmbeddingConfig
from hybrid_rag.errors import EmbeddingInputError, EmbeddingServiceError
from hybrid_rag.index.embeddings import EmbeddingClient
from hybrid_rag.models import Chunk


def test_openai_protocol_and_e5_prefixes(
    embeddings: EmbeddingClient, embedding_requests: list[httpx.Request], sample_chunks: list[Chunk]
) -> None:
    vectors = embeddings.embed_chunks(sample_chunks[:2])
    assert vectors == [[1, 0, 0], [0, 1, 0]]
    request = embedding_requests[0]
    assert str(request.url) == "http://embedding.test/v1/embeddings"
    assert request.method == "POST"
    assert request.headers["authorization"] == "Bearer local"
    body = json.loads(request.content)
    assert body["input"][0] == "passage: Python generators\nGenerators yield items lazily."
    assert body["model"] == "intfloat/multilingual-e5-small"
    assert body["encoding_format"] == "float"
    embeddings.embed_query("  numpy.reshape  ")
    assert json.loads(embedding_requests[-1].content)["input"] == ["query: numpy.reshape"]
    assert embedding_requests[-1].extensions["timeout"]["read"] == 30


def test_reorders_vectors_using_response_indices(sample_chunks: list[Chunk]) -> None:
    def respond(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "data": [
                    {"index": 1, "embedding": [0, 1, 0]},
                    {"index": 0, "embedding": [1, 0, 0]},
                ]
            },
        )

    with httpx.Client(transport=httpx.MockTransport(respond)) as http:
        client = EmbeddingClient(EmbeddingConfig(dimensions=3), http)
        assert client.embed_chunks(sample_chunks[:2]) == [[1, 0, 0], [0, 1, 0]]


@pytest.mark.parametrize(
    "body",
    [
        {},
        {"data": []},
        {"data": [{"index": 1, "embedding": [1, 0, 0]}]},
        {"data": [{"index": 0, "embedding": [1, 0]}]},
        {"data": [{"index": 0, "embedding": [0, 0, 0]}]},
        {"data": [{"index": 0, "embedding": ["bad", 0, 0]}]},
        {"data": [{"index": 0, "embedding": [1, 0, 0]}, {"index": 0, "embedding": [1, 0, 0]}]},
    ],
)
def test_malformed_embeddings_are_errors(body: object) -> None:
    with httpx.Client(
        transport=httpx.MockTransport(lambda request: httpx.Response(200, json=body))
    ) as http:
        client = EmbeddingClient(EmbeddingConfig(dimensions=3), http)
        with pytest.raises(EmbeddingServiceError):
            client.embed_query("question")


@pytest.mark.parametrize("content", [b"not json", b'{"data":[{"index":0,"embedding":[NaN,0,1]}]}'])
def test_invalid_json_and_nonfinite_vectors(content: bytes) -> None:
    transport = httpx.MockTransport(lambda request: httpx.Response(200, content=content))
    with httpx.Client(transport=transport) as http:
        with pytest.raises(EmbeddingServiceError):
            EmbeddingClient(EmbeddingConfig(dimensions=3), http).embed_query("question")


@pytest.mark.parametrize("status", [400, 401, 404, 429, 500, 503])
def test_http_failures_are_logged_and_not_retried(status: int) -> None:
    requests: list[httpx.Request] = []

    def respond(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(status, json={"error": "unavailable"})

    with httpx.Client(transport=httpx.MockTransport(respond)) as http:
        client = EmbeddingClient(EmbeddingConfig(dimensions=3), http)
        with capture_logs() as logs, pytest.raises(EmbeddingServiceError):
            client.embed_query("question")
    assert len(requests) == 1
    assert logs[-1]["event"] == "embedding_request_failed"
    assert logs[-1]["log_level"] == "error"


@pytest.mark.parametrize("code", ["invalid_input", "context_length_exceeded"])
def test_server_input_error_preserves_message_and_code(code: str) -> None:
    message = "Текст превышает 512 токенов. Сократите вопрос."
    transport = httpx.MockTransport(
        lambda request: httpx.Response(400, json={"error": {"message": message, "code": code}})
    )
    with httpx.Client(transport=transport) as http:
        with capture_logs() as logs, pytest.raises(EmbeddingInputError, match="Сократите") as error:
            EmbeddingClient(http_client=http).embed_query("длинный вопрос")
    assert str(error.value) == message and error.value.code == code
    assert logs[-1]["event"] == "embedding_input_rejected"


@pytest.mark.parametrize("error_type", [httpx.ConnectError, httpx.ReadTimeout])
def test_transport_errors(error_type: type[httpx.TransportError]) -> None:
    def fail(request: httpx.Request) -> httpx.Response:
        raise error_type("connection failed", request=request)

    with httpx.Client(transport=httpx.MockTransport(fail)) as http:
        with pytest.raises(EmbeddingServiceError):
            EmbeddingClient(EmbeddingConfig(dimensions=3), http).embed_query("question")


def test_empty_inputs_do_not_call_http(
    embeddings: EmbeddingClient, embedding_requests: list[httpx.Request]
) -> None:
    assert embeddings.embed_chunks([]) == []
    with pytest.raises(ValueError, match="non-whitespace"):
        embeddings.embed_query(" \t\n")
    with pytest.raises(ValueError, match="empty chunk"):
        embeddings.embed_chunks([Chunk("a", " ", 0, 0, 1)])
    assert embedding_requests == []


def test_close_does_not_close_borrowed_session(embedding_http: httpx.Client) -> None:
    EmbeddingClient(http_client=embedding_http).close()
    assert not embedding_http.is_closed


@pytest.mark.parametrize(
    "factory",
    [
        lambda: EmbeddingConfig(dimensions=0),
        lambda: EmbeddingConfig(model=" "),
        lambda: EmbeddingConfig(base_url="file:///tmp/embedding"),
        lambda: EmbeddingConfig(timeout_seconds=0),
        lambda: EmbeddingConfig(timeout_seconds=float("inf")),
    ],
)
def test_invalid_embedding_configuration(factory: Callable[[], EmbeddingConfig]) -> None:
    with pytest.raises(ValueError):
        factory()
