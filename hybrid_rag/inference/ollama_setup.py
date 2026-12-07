import httpx
import structlog

from hybrid_rag.logging_config import configure_logging
from hybrid_rag.rag.prompt import ollama_template
from hybrid_rag.settings import Settings

logger = structlog.get_logger(__name__)


def setup() -> None:
    configure_logging()
    config = Settings.from_env().qwen
    base_url = config.base_url.removesuffix("/v1")
    logger.info("ollama_setup_started", model=config.model)
    try:
        with httpx.Client(timeout=900) as client:
            requests = [
                ("/api/pull", {"model": "qwen2.5:1.5b", "stream": False}),
                (
                    "/api/create",
                    {
                        "model": config.model,
                        "from": "qwen2.5:1.5b",
                        "stream": False,
                        "template": ollama_template(),
                        "parameters": {
                            "num_ctx": config.context_window,
                            "stop": ["<|im_end|>", "<|im_start|>"],
                        },
                    },
                ),
            ]
            for path, body in requests:
                response = client.post(base_url + path, json=body)
                response.raise_for_status()
                if response.json().get("status") != "success":
                    raise RuntimeError(f"Ollama setup did not complete: {response.text}")
    except (httpx.HTTPError, ValueError, RuntimeError):
        logger.exception("ollama_setup_failed", model=config.model)
        raise
    logger.info("ollama_setup_completed", model=config.model)


if __name__ == "__main__":
    setup()
