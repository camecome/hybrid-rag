from collections.abc import Iterator
from pathlib import Path

from bs4 import BeautifulSoup
from bs4.element import Comment, NavigableString, Tag

from hybrid_rag.ingest.sections import TextBlock, build_sections
from hybrid_rag.models import Section

HEADINGS = {"h1", "h2", "h3", "h4", "h5", "h6"}
BLOCK_TAGS = {"p", "div", "section", "article", "li", "pre", "tr", "blockquote", "br"}


def load_html(path: Path) -> Iterator[Section]:
    soup = BeautifulSoup(path.read_text(encoding="utf-8-sig"), "html.parser")
    for element in soup(["script", "style", "head", "noscript"]):
        element.decompose()
    yield from build_sections(str(path), html_blocks(soup.body or soup))


def html_blocks(root: Tag) -> Iterator[TextBlock]:
    parts: list[str] = []
    for element in root.descendants:
        if isinstance(element, Tag):
            if element.name in HEADINGS:
                yield TextBlock("".join(parts))
                parts = []
                yield TextBlock(element.get_text(" ", strip=True), is_heading=True)
            elif element.name in BLOCK_TAGS:
                parts.append("\n")
            elif element.name in {"td", "th"}:
                parts.append("\t")
        elif isinstance(element, NavigableString) and not isinstance(element, Comment):
            if not any(parent.name in HEADINGS for parent in element.parents):
                parts.append(str(element))
    yield TextBlock("".join(parts))
