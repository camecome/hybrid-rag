import structlog

from hybrid_rag.index.retrieval import Retriever, SearchMode
from hybrid_rag.models import CitationReport, RagAnswer
from hybrid_rag.rag.citations import extract_citations
from hybrid_rag.rag.context import ContextBuilder
from hybrid_rag.rag.llm import QwenClient
from hybrid_rag.rag.prompt import REFUSAL_TEXT

logger = structlog.get_logger(__name__)


class RagService:
    def __init__(self, retriever: Retriever, context: ContextBuilder, llm: QwenClient) -> None:
        if context.config != llm.config:
            raise ValueError(
                "Сборка контекста и клиент Qwen должны использовать одинаковые настройки."
            )
        self.retriever = retriever
        self.context = context
        self.llm = llm

    def ask(self, query: str, mode: SearchMode = "hybrid", version: str | None = None) -> RagAnswer:
        query = self.context.validate_query(query)
        result = self.retriever.retrieve(query, mode=mode, version=version)
        if not result.hits:
            logger.info("rag_refused", reason="no_sources", corpus_version=result.corpus_version)
            return RagAnswer(
                REFUSAL_TEXT, result.corpus_version, (), CitationReport((), (), 0, 0), True, 0
            )
        prompt = self.context.build(query, result.hits)
        generation = self.llm.generate(prompt)
        citations = extract_citations(generation.text, prompt.sources)
        refused = generation.text.strip('«»". \n') == REFUSAL_TEXT
        if not refused and not citations.numbers:
            logger.warning("answer_without_citations", corpus_version=result.corpus_version)
        logger.info(
            "rag_completed",
            corpus_version=result.corpus_version,
            refused=refused,
            chunk_count=len(prompt.sources),
            valid_citations=citations.valid_count,
            invalid_citations=citations.invalid_count,
        )
        return RagAnswer(
            generation.text,
            result.corpus_version,
            prompt.sources,
            citations,
            refused,
            prompt.token_count,
            generation.completion_tokens,
            generation.finish_reason == "length",
        )
