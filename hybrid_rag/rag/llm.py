import re
from collections.abc import Sequence
from dataclasses import asdict
from time import perf_counter
from typing import Annotated, Literal

import httpx
import structlog
from pydantic import BaseModel, Field, StrictInt, ValidationError

from hybrid_rag.config import QwenConfig
from hybrid_rag.errors import LLMConfigurationError, LLMServiceError
from hybrid_rag.models import ChatMessage, Generation, PreparedPrompt
from hybrid_rag.rag.prompt import validate_chat_template

logger = structlog.get_logger(__name__)
TokenCount = Annotated[StrictInt, Field(ge=0)]


class _ModelInfo(BaseModel):
    architecture: Literal["qwen2"] = Field(alias="general.architecture")
    context_length: TokenCount = Field(alias="qwen2.context_length")
    add_bos_token: Literal[False] = Field(default=False, alias="tokenizer.ggml.add_bos_token")
    add_eos_token: Literal[False] = Field(default=False, alias="tokenizer.ggml.add_eos_token")


class _OllamaModel(BaseModel):
    template: str
    parameters: str
    model_info: _ModelInfo
    messages: list[dict[str, object]] = Field(default_factory=list)


class _Message(BaseModel):
    role: Literal["assistant"]
    content: str


class _Choice(BaseModel):
    index: Literal[0]
    message: _Message
    finish_reason: Literal["stop", "length"]


class _Usage(BaseModel):
    prompt_tokens: TokenCount
    completion_tokens: TokenCount


class _Completion(BaseModel):
    choices: Annotated[list[_Choice], Field(min_length=1, max_length=1)]
    usage: _Usage | None = None


class QwenClient:
    def __init__(
        self, config: QwenConfig | None = None, http_client: httpx.Client | None = None
    ) -> None:
        self.config = config or QwenConfig()
        self._owns_client = http_client is None
        self._http = http_client or httpx.Client(timeout=self.config.timeout_seconds)

    def close(self) -> None:
        if self._owns_client:
            self._http.close()

    def validate_model(self, messages: Sequence[ChatMessage] | None = None) -> None:
        if messages is None:
            messages = (ChatMessage("system", "Instructions"), ChatMessage("user", "Question"))
        url = self.config.base_url.rstrip("/").removesuffix("/v1") + "/api/show"
        try:
            response = self._http.post(
                url,
                json={"model": self.config.model},
                headers={"Authorization": f"Bearer {self.config.api_key}"},
                timeout=self.config.timeout_seconds,
            )
            response.raise_for_status()
            model = _OllamaModel.model_validate_json(response.content)
            if model.messages:
                raise ValueError("The Ollama model must not contain built-in message history.")
            windows = re.findall(r"(?m)^\s*num_ctx\s+(\d+)\s*$", model.parameters)
            validate_chat_template(model.template, messages)
            if (
                len(windows) != 1
                or int(windows[0]) < self.config.context_window
                or model.model_info.context_length < self.config.context_window
            ):
                raise ValueError(
                    "The Ollama context window is too small, or num_ctx is not explicitly set."
                )
        except httpx.HTTPError as error:
            logger.error("llm_request_failed", operation="show", error=str(error))
            raise LLMServiceError(f"Could not validate the Ollama model: {error}") from error
        except (ValidationError, ValueError) as error:
            logger.error("llm_configuration_invalid", model=self.config.model, error=str(error))
            raise LLMConfigurationError(
                f"The Ollama settings do not match the application: {error} "
                "Create the model from hybrid_rag/inference/qwen.Modelfile."
            ) from error

    def generate(self, prompt: PreparedPrompt) -> Generation:
        if [message.role for message in prompt.messages] != ["system", "user"]:
            raise ValueError("Qwen expects one system instruction and one independent question.")
        if not prompt.sources:
            raise ValueError("Cannot call Qwen without sources.")
        if prompt.token_count > self.config.input_budget:
            raise ValueError("The prompt exceeds the Qwen input budget.")
        self.validate_model(prompt.messages)
        started = perf_counter()
        try:
            response = self._http.post(
                f"{self.config.base_url.rstrip('/')}/chat/completions",
                headers={"Authorization": f"Bearer {self.config.api_key}"},
                json={
                    "model": self.config.model,
                    "messages": [asdict(message) for message in prompt.messages],
                    "max_tokens": self.config.max_answer_tokens,
                    "temperature": self.config.temperature,
                    "stream": False,
                },
                timeout=self.config.timeout_seconds,
            )
            response.raise_for_status()
            completion = _Completion.model_validate_json(response.content)
            choice = completion.choices[0]
            text = choice.message.content.strip()
            if not text:
                raise ValueError("Ollama returned an empty answer.")
            if completion.usage is not None:
                # A mismatch can indicate a different tokenizer or server-side truncation.
                if completion.usage.prompt_tokens != prompt.token_count:
                    raise ValueError("The Ollama input token count differs from the local count.")
                if completion.usage.completion_tokens > self.config.max_answer_tokens:
                    raise ValueError("Ollama exceeded the output token limit.")
        except (httpx.HTTPError, ValidationError, ValueError) as error:
            logger.error("llm_request_failed", operation="chat", error=str(error))
            raise LLMServiceError(f"Qwen generation failed: {error}") from error
        logger.info(
            "llm_completed",
            model=self.config.model,
            chunk_count=len(prompt.sources),
            duration_ms=round((perf_counter() - started) * 1000, 2),
            finish_reason=choice.finish_reason,
        )
        if choice.finish_reason == "length":
            logger.warning("llm_answer_truncated", max_answer_tokens=self.config.max_answer_tokens)
        return Generation(
            text,
            choice.finish_reason,
            completion.usage.completion_tokens if completion.usage is not None else None,
        )
