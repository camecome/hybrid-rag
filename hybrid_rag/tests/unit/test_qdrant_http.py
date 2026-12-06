import json
from uuid import uuid4

import httpx
import pytest
from qdrant_client import QdrantClient
from structlog.testing import capture_logs

from hybrid_rag.config import IndexConfig
from hybrid_rag.errors import VectorStoreError
from hybrid_rag.index.vector_store import VectorStore


def test_alias_switch_is_one_http_transaction() -> None:
    requests: list[httpx.Request] = []
    previous, current = uuid4().hex, uuid4().hex

    def respond(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if request.method == "GET" and request.url.path == "/aliases":
            return httpx.Response(
                200,
                json={
                    "status": "ok",
                    "time": 0,
                    "result": {
                        "aliases": [
                            {
                                "alias_name": "hybrid_rag_current",
                                "collection_name": f"hybrid_rag_{previous}",
                            }
                        ]
                    },
                },
            )
        return httpx.Response(200, json={"result": True, "status": "ok", "time": 0})

    client = QdrantClient(
        url="http://qdrant.test:6333",
        transport=httpx.MockTransport(respond),
        check_compatibility=False,
        timeout=7,
    )
    try:
        VectorStore(IndexConfig(timeout_seconds=7), client).publish_version(current)
    finally:
        client.close()
    writes = [request for request in requests if request.method != "GET"]
    assert len(writes) == 1
    assert writes[0].url.path == "/collections/aliases"
    assert json.loads(writes[0].content) == {
        "actions": [
            {"delete_alias": {"alias_name": "hybrid_rag_current"}},
            {
                "create_alias": {
                    "alias_name": "hybrid_rag_current",
                    "collection_name": f"hybrid_rag_{current}",
                }
            },
        ]
    }
    assert writes[0].extensions["timeout"]["read"] == 7


@pytest.mark.parametrize("status", [401, 500, 503])
def test_remote_qdrant_failure_is_a_technical_error(status: int) -> None:
    def respond(request: httpx.Request) -> httpx.Response:
        return httpx.Response(status, json={"status": {"error": "unavailable"}, "time": 0})

    client = QdrantClient(
        url="http://qdrant.test:6333",
        transport=httpx.MockTransport(respond),
        check_compatibility=False,
    )
    try:
        with capture_logs() as logs, pytest.raises(VectorStoreError):
            VectorStore(client=client).current_version()
        assert logs[-1]["event"] == "qdrant_request_failed"
    finally:
        client.close()
