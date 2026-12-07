from collections import defaultdict
from collections.abc import Iterable


def reciprocal_rank_fusion(
    rankings: Iterable[Iterable[str]], k: int = 60
) -> list[tuple[str, float]]:
    """Merge one-based ranks rather than incomparable raw scores."""
    if k < 0:
        raise ValueError("The RRF constant must be non-negative.")
    scores: dict[str, float] = defaultdict(float)
    for ranking in rankings:
        for rank, source_id in enumerate(dict.fromkeys(ranking), start=1):
            scores[source_id] += 1 / (k + rank)
    return sorted(scores.items(), key=lambda item: (-item[1], item[0]))
