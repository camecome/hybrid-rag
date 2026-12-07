import json
from unittest.mock import patch

import httpx
import pytest
from structlog.testing import capture_logs

from hybrid_rag.inference.ollama_setup import setup


def test_model_setup_downloads_and_configures_context() -> None:
    requests: list[httpx.Request] = []

    def respond(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200, json={"status": "success"})

    http = httpx.Client(transport=httpx.MockTransport(respond))
    with (
        patch("hybrid_rag.inference.ollama_setup.httpx.Client", return_value=http),
        patch("hybrid_rag.inference.ollama_setup.configure_logging"),
    ):
        setup()
    assert http.is_closed
    assert [request.url.path for request in requests] == ["/api/pull", "/api/create"]
    create = json.loads(requests[1].content)
    assert create["parameters"]["num_ctx"] == 8192
    assert "<|im_start|>" in create["template"] and create["stream"] is False


@pytest.mark.parametrize("status", [200, 500])
def test_failed_model_setup_is_logged_and_stops(status: int) -> None:
    http = httpx.Client(
        transport=httpx.MockTransport(
            lambda request: httpx.Response(status, json={"error": "download failed"})
        )
    )
    with (
        patch("hybrid_rag.inference.ollama_setup.httpx.Client", return_value=http),
        patch("hybrid_rag.inference.ollama_setup.configure_logging"),
        capture_logs() as logs,
        pytest.raises((httpx.HTTPError, RuntimeError)),
    ):
        setup()
    assert http.is_closed
    assert logs[-1]["event"] == "ollama_setup_failed"
