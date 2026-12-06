from threading import Lock
from time import perf_counter
from typing import cast

import structlog
import torch
import torch.nn.functional as functional
from tokenizers import Tokenizer
from torch import Tensor, nn
from transformers import AutoModel

from hybrid_rag.config import E5ServerConfig
from hybrid_rag.errors import EmbeddingInputError

logger = structlog.get_logger(__name__)


def mean_pool(hidden: Tensor, mask: Tensor) -> Tensor:
    masked = hidden.masked_fill(~mask[..., None].bool(), 0.0)
    return masked.sum(dim=1) / mask.sum(dim=1)[..., None]


class E5Encoder:
    def __init__(self, config: E5ServerConfig, tokenizer: Tokenizer, model: nn.Module) -> None:
        self.config = config
        self.tokenizer = Tokenizer.from_str(tokenizer.to_str())
        self.tokenizer.no_truncation()
        self.tokenizer.no_padding()
        pad_id = self.tokenizer.token_to_id("<pad>")
        if pad_id is None:
            raise ValueError("У токенизатора E5 отсутствует <pad>.")
        self.tokenizer.enable_padding(pad_id=pad_id, pad_token="<pad>")
        self.model = model.to(config.device).eval()
        self._lock = Lock()

    @classmethod
    def load(cls, config: E5ServerConfig) -> "E5Encoder":
        started = perf_counter()
        logger.info("e5_loading_started", model=config.model, device=config.device)
        torch.set_num_threads(config.cpu_threads)
        tokenizer = Tokenizer.from_pretrained(config.model)
        model = AutoModel.from_pretrained(config.model, trust_remote_code=False)
        encoder = cls(config, tokenizer, model)
        logger.info(
            "e5_loading_completed",
            model=config.model,
            duration_ms=round((perf_counter() - started) * 1000, 2),
        )
        return encoder

    def encode(self, texts: list[str]) -> tuple[list[list[float]], int]:
        if not 0 < len(texts) <= self.config.max_batch_size:
            raise EmbeddingInputError(f"Передайте от 1 до {self.config.max_batch_size} текстов.")
        for text in texts:
            if len(text) > self.config.max_input_chars:
                raise EmbeddingInputError("Текст превышает лимит символов запроса.")
            prefix, separator, content = text.partition(": ")
            if not separator or prefix not in {"query", "passage"} or not content.strip():
                raise EmbeddingInputError(
                    "Каждый текст должен начинаться с query: или passage: и содержать текст."
                )
        started = perf_counter()
        # Один запрос выполняет инференс за раз, чтобы параллельные батчи не исчерпали память.
        with self._lock, torch.inference_mode():
            encodings = self.tokenizer.encode_batch(texts)
            lengths = [sum(encoding.attention_mask) for encoding in encodings]
            if max(lengths) > self.config.max_tokens:
                raise EmbeddingInputError(
                    f"Текст содержит больше {self.config.max_tokens} токенов E5 с учётом префикса. "
                    "Сократите вопрос или размер чанка.",
                    "context_length_exceeded",
                )
            vectors: list[list[float]] = []
            for start in range(0, len(encodings), self.config.inference_batch_size):
                batch = encodings[start : start + self.config.inference_batch_size]
                inputs = torch.tensor(
                    [encoding.ids for encoding in batch], device=self.config.device
                )
                mask = torch.tensor(
                    [encoding.attention_mask for encoding in batch], device=self.config.device
                )
                output = self.model(input_ids=inputs, attention_mask=mask)
                hidden = cast(Tensor, output.last_hidden_state)
                pooled = functional.normalize(mean_pool(hidden, mask), p=2, dim=1)
                if (
                    pooled.shape[1] != self.config.dimensions
                    or not torch.isfinite(pooled).all()
                    or (pooled.norm(dim=1) == 0).any()
                ):
                    raise RuntimeError("E5 вернул некорректные векторы.")
                vectors.extend(pooled.cpu().tolist())
        tokens = sum(lengths)
        logger.info(
            "e5_encoded",
            input_count=len(texts),
            prompt_tokens=tokens,
            duration_ms=round((perf_counter() - started) * 1000, 2),
        )
        return vectors, tokens
