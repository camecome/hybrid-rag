import base64
import json
import logging
import struct
from collections.abc import Callable, Iterator
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from fastapi.testclient import TestClient
from structlog.testing import capture_logs
from tokenizers import Tokenizer, models, pre_tokenizers, processors
from torch import Tensor, nn

from hybrid_rag.config import E5ServerConfig
from hybrid_rag.errors import EmbeddingInputError
from hybrid_rag.inference.e5 import E5Encoder, mean_pool
from hybrid_rag.inference.server import create_app
from hybrid_rag.logging_config import JsonLogFormatter


class TinyModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.batches: list[int] = []

    def forward(self, input_ids: Tensor, attention_mask: Tensor) -> SimpleNamespace:
        assert not self.training and not torch.is_grad_enabled()
        self.batches.append(input_ids.shape[0])
        hidden = input_ids[..., None].float() + torch.arange(384, device=input_ids.device)
        return SimpleNamespace(last_hidden_state=hidden)


@pytest.fixture
def encoder() -> E5Encoder:
    words = ["<unk>", "<pad>", "<s>", "</s>", "query", "passage", ":", "small", "long", "text"]
    tokenizer = Tokenizer(
        models.WordLevel({word: i for i, word in enumerate(words)}, unk_token="<unk>")
    )
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer.post_processor = processors.TemplateProcessing(
        single="<s> $A </s>", special_tokens=[("<s>", 2), ("</s>", 3)]
    )
    return E5Encoder(E5ServerConfig(inference_batch_size=2), tokenizer, TinyModel())


@pytest.fixture
def client(encoder: E5Encoder) -> Iterator[TestClient]:
    with patch("hybrid_rag.inference.server.E5Encoder.load", return_value=encoder) as load:
        with TestClient(create_app(encoder.config)) as client:
            yield client
        load.assert_called_once_with(encoder.config)


def test_mean_pool_excludes_padding() -> None:
    hidden = torch.tensor([[[1.0, 3.0], [3.0, 5.0], [100.0, 100.0]]])
    assert torch.equal(mean_pool(hidden, torch.tensor([[1, 1, 0]])), torch.tensor([[2.0, 4.0]]))


def test_padding_batching_normalization_and_token_usage(encoder: E5Encoder) -> None:
    alone, tokens = encoder.encode(["query: small"])
    together, total = encoder.encode(["query: small", "passage: long long text", "query: small"])
    assert tokens == 5 and total == 17
    assert together[0] == pytest.approx(alone[0], abs=1e-6)
    assert together[2] == pytest.approx(alone[0], abs=1e-6)
    assert torch.tensor(together).norm(dim=1).tolist() == pytest.approx([1.0, 1.0, 1.0])
    assert isinstance(encoder.model, TinyModel)
    assert encoder.model.batches == [1, 2, 1]


@pytest.mark.parametrize(
    "texts",
    [
        [],
        [""],
        [" "],
        ["query: "],
        ["missing prefix"],
        ["passage:text"],
        ["query: small"] * 65,
        ["query: " + "a" * 20001],
    ],
)
def test_invalid_inputs_never_run_model(encoder: E5Encoder, texts: list[str]) -> None:
    with pytest.raises(EmbeddingInputError):
        encoder.encode(texts)
    assert isinstance(encoder.model, TinyModel) and encoder.model.batches == []


def test_exact_token_limit_and_no_silent_truncation(encoder: E5Encoder) -> None:
    encoder.config = replace(encoder.config, max_tokens=5)
    encoder.encode(["query: small"])
    with pytest.raises(EmbeddingInputError, match="5 E5 tokens") as error:
        encoder.encode(["query: small text"])
    assert error.value.code == "context_length_exceeded"


@pytest.mark.parametrize("encoding_format", ["float", "base64"])
@pytest.mark.parametrize("texts", ["query: small", ["query: small", "passage: long text"]])
def test_openai_response_shape(
    client: TestClient, encoding_format: str, texts: str | list[str]
) -> None:
    response = client.post(
        "/v1/embeddings",
        json={
            "model": E5ServerConfig().model,
            "input": texts,
            "encoding_format": encoding_format,
            "dimensions": 384,
        },
    )
    assert response.status_code == 200
    data = response.json()
    size = 1 if isinstance(texts, str) else len(texts)
    assert data["object"] == "list" and len(data["data"]) == size
    assert data["usage"]["total_tokens"] == data["usage"]["prompt_tokens"]
    for i, item in enumerate(data["data"]):
        assert item["index"] == i and item["object"] == "embedding"
        vector = (
            item["embedding"]
            if encoding_format == "float"
            else struct.unpack("<384f", base64.b64decode(item["embedding"]))
        )
        assert len(vector) == 384
        assert torch.tensor(vector).norm().item() == pytest.approx(1.0)


@pytest.mark.parametrize(
    ("body", "status", "code"),
    [
        ({"input": "query: small"}, 400, "invalid_request"),
        ({"model": "wrong", "input": "query: small"}, 404, "model_not_found"),
        ({"input": [1, 2, 3]}, 400, "invalid_request"),
        ({"input": []}, 400, "invalid_input"),
        ({"input": " "}, 400, "invalid_input"),
        ({"input": "query: small", "dimensions": 12}, 400, "unsupported_dimensions"),
        ({"input": "query: small", "encoding_format": "other"}, 400, "invalid_request"),
        ({"input": "query: small", "unknown": True}, 400, "invalid_request"),
    ],
)
def test_request_errors(
    client: TestClient, body: dict[str, object], status: int, code: str
) -> None:
    payload = {"model": E5ServerConfig().model, **body}
    if code == "invalid_request" and body == {"input": "query: small"}:
        payload.pop("model")
    response = client.post("/v1/embeddings", json=payload)
    assert response.status_code == status
    assert response.json()["error"]["code"] == code


def test_malformed_json(client: TestClient) -> None:
    assert (
        client.post(
            "/v1/embeddings", content="{", headers={"Content-Type": "application/json"}
        ).status_code
        == 400
    )


def test_health_models_and_not_ready(client: TestClient) -> None:
    assert client.get("/health").json()["status"] == "ok"
    assert client.get("/v1/models").json()["data"][0]["id"] == E5ServerConfig().model


def test_without_lifespan_is_not_ready() -> None:
    client = TestClient(create_app())
    assert client.get("/health").status_code == 503
    response = client.post(
        "/v1/embeddings", json={"model": E5ServerConfig().model, "input": "query: small"}
    )
    assert response.status_code == 503
    client.close()


def test_inference_failure_logs_and_returns_503(client: TestClient, encoder: E5Encoder) -> None:
    with (
        patch.object(encoder, "encode", side_effect=RuntimeError("out of memory")),
        capture_logs() as logs,
    ):
        response = client.post(
            "/v1/embeddings", json={"model": encoder.config.model, "input": "query: small"}
        )
    assert response.status_code == 503
    assert response.json()["error"]["code"] == "inference_failed"
    assert any(log["event"] == "e5_inference_failed" for log in logs)
    assert logs[-1]["status"] == 503


def test_load_failure_does_not_report_ready() -> None:
    with patch("hybrid_rag.inference.server.E5Encoder.load", side_effect=OSError("missing model")):
        with capture_logs() as logs, pytest.raises(OSError):
            with TestClient(create_app()):
                pass
        assert logs[-1]["event"] == "e5_loading_failed"


def test_standard_logs_are_json() -> None:
    record = logging.LogRecord("uvicorn", logging.INFO, "", 1, "Started %s", ("server",), None)
    data = json.loads(JsonLogFormatter().format(record))
    assert data["event"] == "Started server" and data["level"] == "info"


@pytest.mark.parametrize(
    "factory",
    [
        lambda: E5ServerConfig(device="wrong"),
        lambda: E5ServerConfig(port=0),
        lambda: E5ServerConfig(dimensions=12),
        lambda: E5ServerConfig(max_tokens=513),
        lambda: E5ServerConfig(inference_batch_size=0),
        lambda: E5ServerConfig(cpu_threads=0),
    ],
)
def test_invalid_settings(factory: Callable[[], E5ServerConfig]) -> None:
    with pytest.raises(ValueError):
        factory()
