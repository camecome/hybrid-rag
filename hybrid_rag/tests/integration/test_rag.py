from dataclasses import replace
from unittest.mock import patch

import httpx
import pytest
from structlog.testing import capture_logs

from hybrid_rag.errors import (
    IndexNotReadyError,
    LLMServiceError,
    QueryTooLongError,
    VectorStoreError,
)
from hybrid_rag.index.indexing import Indexer
from hybrid_rag.models import Chunk, Generation
from hybrid_rag.rag.pipeline import RagService
from hybrid_rag.rag.prompt import REFUSAL_TEXT


def test_retrieval_to_cited_answer(
    rag: RagService,
    indexer: Indexer,
    sample_chunks: list[Chunk],
    qwen_requests: list[httpx.Request],
) -> None:
    corpus = indexer.index_chunks(sample_chunks)
    answer = rag.ask("Как изменить форму массива numpy?")
    assert not answer.refused and not answer.truncated
    assert answer.corpus_version == corpus.version
    assert answer.citations.numbers == (1,)
    assert answer.sources[0].chunk.source == "numpy.md"
    assert answer.sources[0].text == sample_chunks[1].text
    assert answer.input_tokens > 0 and answer.completion_tokens == 12
    assert len(qwen_requests) == 2


def test_no_sources_refuses_without_calling_ollama(
    rag: RagService,
    indexer: Indexer,
    sample_chunks: list[Chunk],
    qwen_requests: list[httpx.Request],
) -> None:
    indexer.index_chunks(sample_chunks)
    answer = rag.ask("несуществующийтермин", mode="bm25")
    assert answer.text == REFUSAL_TEXT and answer.refused
    assert answer.sources == () and answer.citations.numbers == ()
    assert answer.input_tokens == 0 and answer.completion_tokens is None
    assert qwen_requests == []


@pytest.mark.parametrize(
    "question",
    [
        "Какой пароль у администратора?",
        "Какова зарплата автора документа?",
        "Кто выиграл чемпионат мира?",
    ],
)
def test_model_refusal_for_unanswerable_questions(
    rag: RagService,
    indexer: Indexer,
    sample_chunks: list[Chunk],
    qwen_reply: dict[str, str],
    question: str,
) -> None:
    indexer.index_chunks(sample_chunks)
    qwen_reply["content"] = f"«{REFUSAL_TEXT}»."
    answer = rag.ask(question)
    assert answer.refused and answer.citations.numbers == ()
    assert answer.sources


def test_invalid_and_missing_citations_are_visible_not_fabricated(
    rag: RagService,
    indexer: Indexer,
    sample_chunks: list[Chunk],
    qwen_reply: dict[str, str],
) -> None:
    indexer.index_chunks(sample_chunks)
    qwen_reply["content"] = "Ответ [99] без подтверждения."
    with capture_logs() as logs:
        answer = rag.ask("numpy")
    assert answer.text == qwen_reply["content"]
    assert answer.citations.invalid == ("[99]",)
    assert answer.citations.numbers == () and not answer.refused
    assert {"invalid_citations", "answer_without_citations"} <= {log["event"] for log in logs}


def test_unknown_index_is_not_an_answer_refusal(
    rag: RagService, qwen_requests: list[httpx.Request]
) -> None:
    with pytest.raises(IndexNotReadyError, match="Upload documents"):
        rag.ask("numpy")
    assert qwen_requests == []


@pytest.mark.parametrize("query", [" ", "x" * 10000])
def test_invalid_question_rejected_before_retrieval(rag: RagService, query: str) -> None:
    with patch.object(rag.retriever, "retrieve") as retrieve:
        with pytest.raises(QueryTooLongError if len(query) > 10 else ValueError):
            rag.ask(query)
    retrieve.assert_not_called()


def test_technical_failures_propagate(
    rag: RagService, indexer: Indexer, sample_chunks: list[Chunk]
) -> None:
    with patch.object(rag.retriever, "retrieve", side_effect=VectorStoreError("offline")):
        with pytest.raises(VectorStoreError):
            rag.ask("q")
    indexer.index_chunks(sample_chunks)
    with patch.object(rag.llm, "generate", side_effect=LLMServiceError("timeout")):
        with pytest.raises(LLMServiceError):
            rag.ask("numpy")


def test_answer_keeps_sources_from_version_used_for_retrieval(
    rag: RagService,
    indexer: Indexer,
    sample_chunks: list[Chunk],
) -> None:
    original = indexer.index_chunks(sample_chunks)

    def generate_and_publish_new_corpus() -> Generation:
        indexer.index_chunks([Chunk("new.md", "another corpus", 0, 0, 14)])
        return Generation("NumPy [1]", "stop", 4)

    with patch.object(
        rag.llm, "generate", side_effect=lambda prompt: generate_and_publish_new_corpus()
    ):
        answer = rag.ask("numpy", version=original.version)
    assert answer.corpus_version == original.version
    assert answer.sources[0].chunk.source == "numpy.md"
    assert rag.retriever.versions.store.current_version() != original.version


def test_output_limit_is_exposed(
    rag: RagService,
    indexer: Indexer,
    sample_chunks: list[Chunk],
    qwen_reply: dict[str, str],
) -> None:
    indexer.index_chunks(sample_chunks)
    qwen_reply["finish_reason"] = "length"
    assert rag.ask("numpy").truncated


def test_different_context_and_client_settings_are_rejected(rag: RagService) -> None:
    rag.llm.config = replace(rag.llm.config, max_answer_tokens=1)
    with pytest.raises(ValueError, match="same settings"):
        RagService(rag.retriever, rag.context, rag.llm)
