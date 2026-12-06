import json
from dataclasses import replace

import httpx
import pytest
from structlog.testing import capture_logs

from hybrid_rag.config import QwenConfig
from hybrid_rag.errors import LLMConfigurationError, LLMServiceError
from hybrid_rag.models import ChatMessage, SearchHit
from hybrid_rag.rag.context import ContextBuilder
from hybrid_rag.rag.llm import QwenClient
from hybrid_rag.rag.prompt import ollama_template, validate_chat_template


def model_details() -> dict[str, object]:
    return {
        "template": ollama_template(),
        "parameters": "temperature 0\nnum_ctx 8192\n",
        "model_info": {"general.architecture": "qwen2", "qwen2.context_length": 32768},
    }


def test_jinja_template_matches_chatml_for_actual_messages(
    context: ContextBuilder, search_hits: list[SearchHit]
) -> None:
    prompt = context.build("Что означает {{ 7 * 7 }}?", search_hits)
    template = (
        "{% for message in messages %}"
        "{{ '<|im_start|>' + message.role + '\n' + message.content + '<|im_end|>\n' }}"
        "{% endfor %}"
        "{% if add_generation_prompt %}{{ '<|im_start|>assistant\n' }}{% endif %}"
    )
    paths: list[str] = []

    def respond(request: httpx.Request) -> httpx.Response:
        paths.append(request.url.path)
        if request.url.path == "/api/show":
            return httpx.Response(200, json=model_details() | {"template": template})
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "Ответ [1]"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": prompt.token_count, "completion_tokens": 5},
            },
        )

    with httpx.Client(transport=httpx.MockTransport(respond)) as http:
        assert QwenClient(context.config, http).generate(prompt).text == "Ответ [1]"
    assert paths == ["/api/show", "/v1/chat/completions"]


@pytest.mark.parametrize(
    "template",
    [
        "{% broken %}",
        "{{ messages[0].__class__.__mro__ }}",
        "{% for message in messages %}{{ message.content }}{% endfor %}",
    ],
)
def test_unsafe_or_different_jinja_template_is_rejected(template: str) -> None:
    with pytest.raises(ValueError):
        validate_chat_template(template, (ChatMessage("system", "Правила"),))


def test_http_request_and_server_usage(
    qwen: QwenClient,
    context: ContextBuilder,
    search_hits: list[SearchHit],
    qwen_requests: list[httpx.Request],
) -> None:
    prompt = context.build("numpy", search_hits)
    with capture_logs() as logs:
        result = qwen.generate(prompt)
    assert result.finish_reason == "stop" and result.completion_tokens == 12
    assert [request.url.path for request in qwen_requests] == ["/api/show", "/v1/chat/completions"]
    request = qwen_requests[1]
    body = json.loads(request.content)
    assert body["model"] == qwen.config.model
    assert body["max_tokens"] == qwen.config.max_answer_tokens
    assert body["temperature"] == 0 and body["stream"] is False
    assert [message["role"] for message in body["messages"]] == ["system", "user"]
    assert body["messages"][1]["content"] == prompt.messages[1].content
    assert request.headers["authorization"] == "Bearer ollama"
    assert request.extensions["timeout"]["read"] == qwen.config.timeout_seconds
    assert logs[-1]["event"] == "llm_completed"


@pytest.mark.parametrize(
    "change",
    [
        {"template": "another template"},
        {"template": ollama_template().rstrip("\n")},
        {"parameters": "temperature 0.1"},
        {"parameters": "num_ctx 1024"},
        {"parameters": "num_ctx 8192\nnum_ctx 16384"},
        {"messages": [{"role": "user", "content": "previous conversation"}]},
        {
            "model_info": {
                "general.architecture": "qwen2",
                "qwen2.context_length": 32768,
                "tokenizer.ggml.add_bos_token": True,
            }
        },
        {"model_info": {"general.architecture": "llama", "llama.context_length": 8192}},
        {"model_info": {"general.architecture": "qwen2", "qwen2.context_length": 1024}},
    ],
)
def test_configuration_mismatch_stops_before_generation(
    change: dict[str, object],
    context: ContextBuilder,
    search_hits: list[SearchHit],
) -> None:
    paths: list[str] = []

    def respond(request: httpx.Request) -> httpx.Response:
        paths.append(request.url.path)
        return httpx.Response(200, json=model_details() | change)

    with httpx.Client(transport=httpx.MockTransport(respond)) as http:
        with pytest.raises(LLMConfigurationError, match="не согласованы"):
            QwenClient(context.config, http).generate(context.build("q", search_hits))
    assert paths == ["/api/show"]


@pytest.mark.parametrize("stage", ["show", "chat"])
@pytest.mark.parametrize("failure", ["timeout", "connection", "401", "404", "500", "invalid_json"])
def test_service_errors_are_not_refusals(
    stage: str,
    failure: str,
    context: ContextBuilder,
    search_hits: list[SearchHit],
) -> None:
    paths: list[str] = []

    def respond(request: httpx.Request) -> httpx.Response:
        paths.append(request.url.path)
        if stage == "chat" and request.url.path == "/api/show":
            return httpx.Response(200, json=model_details())
        if failure == "timeout":
            raise httpx.ReadTimeout("slow", request=request)
        if failure == "connection":
            raise httpx.ConnectError("offline", request=request)
        if failure == "invalid_json":
            return httpx.Response(200, content=b"not json")
        return httpx.Response(int(failure), json={"error": "failed"})

    with httpx.Client(transport=httpx.MockTransport(respond)) as http:
        with capture_logs() as logs, pytest.raises(LLMServiceError):
            QwenClient(context.config, http).generate(context.build("q", search_hits))
    assert len(paths) == (1 if stage == "show" else 2)
    assert logs[-1]["log_level"] == "error"


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"choices": []},
        {
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": " "},
                    "finish_reason": "stop",
                }
            ]
        },
        {
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": None},
                    "finish_reason": "stop",
                }
            ]
        },
        {
            "choices": [
                {"index": 0, "message": {"role": "user", "content": "bad"}, "finish_reason": "stop"}
            ]
        },
        {
            "choices": [
                {
                    "index": 1,
                    "message": {"role": "assistant", "content": "bad"},
                    "finish_reason": "stop",
                }
            ]
        },
        {
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": "bad"},
                    "finish_reason": "tool_calls",
                }
            ]
        },
    ],
)
def test_malformed_completions(
    payload: dict[str, object],
    context: ContextBuilder,
    search_hits: list[SearchHit],
) -> None:
    def respond(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200, json=model_details() if request.url.path == "/api/show" else payload
        )

    with httpx.Client(transport=httpx.MockTransport(respond)) as http:
        with pytest.raises(LLMServiceError):
            QwenClient(context.config, http).generate(context.build("q", search_hits))


@pytest.mark.parametrize("usage", [None, "matching", "shortened", "too_much_output", "negative"])
def test_token_usage_detects_server_truncation(
    usage: str | None,
    context: ContextBuilder,
    search_hits: list[SearchHit],
) -> None:
    prompt = context.build("q", search_hits)
    payload: dict[str, object] = {
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": "Answer [1]"},
                "finish_reason": "stop",
            }
        ]
    }
    if usage is not None:
        payload["usage"] = {
            "prompt_tokens": prompt.token_count - (1 if usage == "shortened" else 0),
            "completion_tokens": context.config.max_answer_tokens + 1
            if usage == "too_much_output"
            else (-1 if usage == "negative" else 3),
        }

    def respond(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200, json=model_details() if request.url.path == "/api/show" else payload
        )

    with httpx.Client(transport=httpx.MockTransport(respond)) as http:
        client = QwenClient(context.config, http)
        if usage in {None, "matching"}:
            result = client.generate(prompt)
            assert result.completion_tokens == (None if usage is None else 3)
        else:
            with pytest.raises(LLMServiceError):
                client.generate(prompt)


def test_length_limit_is_visible(
    qwen: QwenClient,
    qwen_reply: dict[str, str],
    context: ContextBuilder,
    search_hits: list[SearchHit],
) -> None:
    qwen_reply["finish_reason"] = "length"
    with capture_logs() as logs:
        result = qwen.generate(context.build("q", search_hits))
    assert result.finish_reason == "length"
    assert logs[-1]["event"] == "llm_answer_truncated"


def test_no_sources_and_oversized_prompt_never_call_http(
    qwen: QwenClient,
    context: ContextBuilder,
    search_hits: list[SearchHit],
    qwen_requests: list[httpx.Request],
) -> None:
    with pytest.raises(ValueError, match="без источников"):
        qwen.generate(context.build("q", []))
    prompt = context.build("q", search_hits)
    with pytest.raises(ValueError, match="независимый вопрос"):
        qwen.generate(replace(prompt, messages=prompt.messages + prompt.messages))
    with pytest.raises(ValueError, match="превышает"):
        qwen.generate(replace(prompt, token_count=qwen.config.input_budget + 1))
    assert qwen_requests == []


def test_client_does_not_close_borrowed_session(qwen: QwenClient, qwen_http: httpx.Client) -> None:
    qwen.close()
    assert not qwen_http.is_closed


def test_client_closes_own_session() -> None:
    client = QwenClient(QwenConfig())
    client.close()
    assert client._http.is_closed
