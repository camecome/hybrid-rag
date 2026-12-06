from typing import Literal

from pydantic import BaseModel, ConfigDict
from rank_bm25 import BM25Plus

from hybrid_rag.errors import IndexConsistencyError
from hybrid_rag.index.text_processing import tokenize
from hybrid_rag.models import Chunk, CorpusInfo


class BM25Data(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    format_version: Literal[1] = 1
    info: CorpusInfo
    source_ids: list[str]
    tokens: list[list[str]]


class BM25Index:
    def __init__(self, data: BM25Data) -> None:
        size = len(data.source_ids)
        if size == 0 or size != data.info.chunk_count or size != len(data.tokens):
            raise IndexConsistencyError("В кеше BM25 не совпадают количества чанков и токенов.")
        if len(set(data.source_ids)) != size:
            raise IndexConsistencyError("В кеше BM25 повторяются идентификаторы чанков.")
        self.data = data
        self._terms = [set(tokens) for tokens in data.tokens]
        config = data.info.bm25_config
        # BM25Plus сохраняет положительный IDF и на корпусе из одного-двух документов.
        self._bm25 = (
            BM25Plus(data.tokens, k1=config.k1, b=config.b, delta=config.delta)
            if any(data.tokens)
            else None
        )

    @classmethod
    def from_chunks(cls, info: CorpusInfo, chunks: dict[str, Chunk]) -> "BM25Index":
        source_ids = sorted(chunks)
        tokens = [
            tokenize(f"{chunks[source_id].heading or ''}\n{chunks[source_id].text}")
            for source_id in source_ids
        ]
        return cls(BM25Data(info=info, source_ids=source_ids, tokens=tokens))

    def search(self, query: str, limit: int) -> list[tuple[str, float]]:
        if limit <= 0:
            raise ValueError("Количество результатов должно быть положительным.")
        tokens = tokenize(query)
        if not tokens or self._bm25 is None:
            return []
        scores = self._bm25.get_scores(tokens)
        query_terms = set(tokens)
        # В BM25Plus добавка delta даёт ненулевой score даже при отсутствии совпадений.
        matches = [
            (source_id, float(scores[index]))
            for index, source_id in enumerate(self.data.source_ids)
            if query_terms & self._terms[index]
        ]
        return sorted(matches, key=lambda item: (-item[1], item[0]))[:limit]
