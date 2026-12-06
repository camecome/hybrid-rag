from uuid import uuid4

import pytest

from hybrid_rag.config import BM25Config, RetrievalConfig
from hybrid_rag.errors import IndexConsistencyError
from hybrid_rag.index.bm25 import BM25Data, BM25Index
from hybrid_rag.index.fusion import reciprocal_rank_fusion
from hybrid_rag.index.text_processing import tokenize
from hybrid_rag.models import Chunk, CorpusInfo


def test_rrf_combines_ranks_and_deduplicates() -> None:
    result = reciprocal_rank_fusion([["a", "b", "b"], ["b", "c"]], k=60)
    assert [source_id for source_id, _ in result] == ["b", "a", "c"]
    assert result[0][1] == pytest.approx(1 / 62 + 1 / 61)
    assert result[1][1] == pytest.approx(1 / 61)


def test_rrf_has_deterministic_ties_and_handles_empty_rankings() -> None:
    assert reciprocal_rank_fusion([["b"], ["a"]], k=0) == [("a", 1), ("b", 1)]
    assert reciprocal_rank_fusion([[], []]) == []
    with pytest.raises(ValueError):
        reciprocal_rank_fusion([], k=-1)


def test_tokenization_handles_cyrillic_and_api_names() -> None:
    assert tokenize("ПРИВЕТ, numpy.reshape(foo_bar)!") == ["привет", "numpy", "reshape", "foo_bar"]


def test_bm25_returns_only_matching_chunks(sample_chunks: list[Chunk]) -> None:
    info = CorpusInfo(uuid4().hex, "model", 3, 3, BM25Config())
    index = BM25Index.from_chunks(info, {str(i): chunk for i, chunk in enumerate(sample_chunks)})
    assert [source_id for source_id, _ in index.search("NUMPY.RESHAPE", 5)] == ["1"]
    assert index.search("unknownterm", 5) == []
    assert index.search("...", 5) == []
    with pytest.raises(ValueError):
        index.search("Python", 0)


@pytest.mark.parametrize("count", [1, 2])
def test_bm25_finds_common_term_even_in_tiny_corpus(count: int) -> None:
    chunks = {str(i): Chunk(str(i), "shared term", 0, 0, 11) for i in range(count)}
    info = CorpusInfo(uuid4().hex, "model", 3, count, BM25Config())
    result = BM25Index.from_chunks(info, chunks).search("shared", 5)
    assert len(result) == count
    assert all(score > 0 for _, score in result)


def test_bm25_uses_heading_and_handles_no_word_tokens() -> None:
    info = CorpusInfo(uuid4().hex, "model", 3, 1, BM25Config())
    chunk = Chunk("a", "...", 0, 0, 3, "Important")
    assert BM25Index.from_chunks(info, {"a": chunk}).search("important", 5)
    empty_terms = Chunk("a", "...", 0, 0, 3)
    assert BM25Index.from_chunks(info, {"a": empty_terms}).search("word", 5) == []


@pytest.mark.parametrize("ids,tokens", [([], []), (["a"], []), (["a", "a"], [["x"], ["x"]])])
def test_bm25_rejects_incomplete_or_duplicate_cache(
    ids: list[str], tokens: list[list[str]]
) -> None:
    info = CorpusInfo(uuid4().hex, "model", 3, len(ids), BM25Config())
    with pytest.raises(IndexConsistencyError):
        BM25Index(BM25Data(info=info, source_ids=ids, tokens=tokens))


@pytest.mark.parametrize(
    "k1,b,delta", [(0, 0.75, 1), (1.5, 2, 1), (1.5, 0.75, -1), (float("nan"), 0.5, 1)]
)
def test_bm25_rejects_invalid_parameters(k1: float, b: float, delta: float) -> None:
    with pytest.raises(ValueError):
        BM25Config(k1, b, delta)


@pytest.mark.parametrize("candidates,top_k,rrf_k", [(0, 1, 60), (2, 3, 60), (5, 1, -1)])
def test_search_rejects_invalid_parameters(candidates: int, top_k: int, rrf_k: int) -> None:
    with pytest.raises(ValueError):
        RetrievalConfig(candidates, top_k, rrf_k)
