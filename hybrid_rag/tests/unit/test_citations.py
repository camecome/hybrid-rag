import pytest
from structlog.testing import capture_logs

from hybrid_rag.models import SearchHit
from hybrid_rag.rag.citations import extract_citations
from hybrid_rag.rag.context import ContextBuilder


@pytest.mark.parametrize(
    ("text", "numbers", "invalid", "valid_count", "invalid_count"),
    [
        ("Ответ [2], затем [1] и снова [2].", (2, 1), (), 3, 0),
        ("Ответ [0] [99] [99] [01] [1]", (1,), ("[0]", "[99]", "[01]"), 1, 4),
        ("Нет ссылок; [abc], [1, 2], [-1] не являются форматом [n].", (), (), 0, 0),
        ("[" + "9" * 5000 + "]", (), ("[" + "9" * 5000 + "]",), 0, 1),
    ],
)
def test_citations_map_only_to_supplied_sources(
    context: ContextBuilder,
    search_hits: list[SearchHit],
    text: str,
    numbers: tuple[int, ...],
    invalid: tuple[str, ...],
    valid_count: int,
    invalid_count: int,
) -> None:
    sources = context.build("q", search_hits[:2]).sources
    with capture_logs() as logs:
        report = extract_citations(text, sources)
    assert report.numbers == numbers
    assert report.invalid == invalid
    assert (report.valid_count, report.invalid_count) == (valid_count, invalid_count)
    assert any(log["event"] == "invalid_citations" for log in logs) == bool(invalid_count)
    assert [sources[number - 1].source_id for number in report.numbers] == [
        search_hits[number - 1].source_id for number in numbers
    ]
