from collections import defaultdict
from collections.abc import Iterable


def reciprocal_rank_fusion(
    rankings: Iterable[Iterable[str]], k: int = 60
) -> list[tuple[str, float]]:
    """Объединяет позиции с нумерацией от 1, а не несопоставимые исходные скоры."""
    if k < 0:
        raise ValueError("Константа RRF должна быть неотрицательной.")
    scores: dict[str, float] = defaultdict(float)
    for ranking in rankings:
        for rank, source_id in enumerate(dict.fromkeys(ranking), start=1):
            scores[source_id] += 1 / (k + rank)
    return sorted(scores.items(), key=lambda item: (-item[1], item[0]))
