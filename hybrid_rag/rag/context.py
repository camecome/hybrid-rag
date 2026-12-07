from collections.abc import Sequence
from dataclasses import replace

import structlog
from tokenizers import Tokenizer

from hybrid_rag.config import QwenConfig
from hybrid_rag.errors import ContextBudgetError, QueryTooLongError
from hybrid_rag.models import PreparedPrompt, SearchHit, SourceExcerpt
from hybrid_rag.rag.prompt import build_messages, render_chatml

logger = structlog.get_logger(__name__)


class ContextBuilder:
    def __init__(self, tokenizer: Tokenizer, config: QwenConfig | None = None) -> None:
        self.config = config or QwenConfig()
        self.tokenizer = Tokenizer.from_str(tokenizer.to_str())
        # Disable truncation on a copy so overflow remains visible.
        self.tokenizer.no_truncation()
        self.tokenizer.no_padding()
        if any(
            self.tokenizer.token_to_id(token) is None for token in ("<|im_start|>", "<|im_end|>")
        ):
            raise ValueError("The tokenizer must support the Qwen ChatML special tokens.")
        if self._prepare("", ()).token_count >= self.config.input_budget:
            raise ContextBudgetError(
                "The instructions do not fit in the context window. Increase the input budget."
            )

    def validate_query(self, query: str) -> str:
        query = query.strip()
        if not query:
            raise ValueError("The question must contain non-whitespace text.")
        if self._prepare(query, ()).token_count > self.config.input_budget:
            raise QueryTooLongError(
                "The question is too long for the Qwen context window. Please shorten it."
            )
        return query

    def build(self, query: str, hits: Sequence[SearchHit]) -> PreparedPrompt:
        query = self.validate_query(query)
        sources: list[SourceExcerpt] = []
        for hit in hits:
            if not hit.chunk.text.strip():
                raise ValueError("The source contains no text.")
            source = SourceExcerpt(
                len(sources) + 1,
                hit.source_id,
                hit.chunk,
                hit.chunk.text,
                hit.chunk.start_char,
                hit.chunk.end_char,
            )
            if self._prepare(query, [*sources, source]).token_count <= self.config.input_budget:
                sources.append(source)
            else:
                if not sources:
                    sources.append(self._shorten(query, source))
                # Keep the ranking prefix and drop less relevant chunks.
                break
        prompt = self._prepare(query, sources)
        logger.info(
            "context_prepared",
            candidate_count=len(hits),
            chunk_count=len(sources),
            input_tokens=prompt.token_count,
            max_answer_tokens=self.config.max_answer_tokens,
            truncated_sources=sum(source.truncated for source in sources),
        )
        return prompt

    def _prepare(self, query: str, sources: Sequence[SourceExcerpt]) -> PreparedPrompt:
        messages = build_messages(query, sources)
        count = len(self.tokenizer.encode(render_chatml(messages), add_special_tokens=False).ids)
        return PreparedPrompt(messages, tuple(sources), count)

    def _shorten(self, query: str, source: SourceExcerpt) -> SourceExcerpt:
        offsets = self.tokenizer.encode(source.text, add_special_tokens=False).offsets
        boundaries = sorted({end for _, end in offsets if end > 0})
        low, high = 0, len(boundaries) - 1
        best: SourceExcerpt | None = None
        while low <= high:
            middle = (low + high) // 2
            end = boundaries[middle]
            excerpt = replace(source, text=source.text[:end], end_char=source.start_char + end)
            if self._prepare(query, [excerpt]).token_count <= self.config.input_budget:
                if excerpt.text.strip():
                    best = excerpt
                low = middle + 1
            else:
                high = middle - 1
        if best is None:
            raise ContextBudgetError(
                "Even a short source excerpt does not fit. Shorten the question "
                "or increase the Qwen input budget."
            )
        return best
