from collections.abc import Iterable, Iterator
from dataclasses import dataclass

from hybrid_rag.models import PageSpan, Section


@dataclass(frozen=True)
class TextBlock:
    text: str
    is_heading: bool = False
    page: int | None = None


def build_sections(source: str, blocks: Iterable[TextBlock]) -> Iterator[Section]:
    """Собирает один раздел в памяти; соседние заголовки без тела объединяет через / ."""
    heading: str | None = None
    heading_page: int | None = None
    parts: list[str] = []
    pages: list[PageSpan] = []
    length = 0

    for block in blocks:
        text = block.text.strip("\n\r")
        if not text.strip():
            continue
        if block.is_heading:
            if parts:
                yield Section(source, "\n\n".join(parts), heading, tuple(pages))
                parts, pages, length = [], [], 0
                heading = text.strip()
            else:
                heading = f"{heading} / {text.strip()}" if heading else text.strip()
            heading_page = block.page
            continue

        start = length + (2 if parts else 0)
        parts.append(text)
        length = start + len(text)
        if block.page is not None:
            pages.append(PageSpan(block.page, start, length))

    if parts:
        yield Section(source, "\n\n".join(parts), heading, tuple(pages))
    elif heading:
        # Документ, состоящий только из заголовка, всё же содержит извлечённый текст.
        heading_pages = (PageSpan(heading_page, 0, len(heading)),) if heading_page else ()
        yield Section(source, heading, heading, heading_pages)
