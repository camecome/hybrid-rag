from collections.abc import Iterator
from pathlib import Path

from markdown_it import MarkdownIt

from hybrid_rag.ingest.sections import TextBlock, build_sections
from hybrid_rag.models import Section


def load_markdown(path: Path) -> Iterator[Section]:
    text = path.read_text(encoding="utf-8-sig")
    yield from build_sections(str(path), markdown_blocks(text))


def markdown_blocks(text: str) -> Iterator[TextBlock]:
    lines = text.splitlines(keepends=True)
    tokens = MarkdownIt("commonmark").parse(text)
    cursor = 0
    for index, token in enumerate(tokens):
        if token.type != "heading_open" or token.level != 0 or token.map is None:
            continue
        start, end = token.map
        yield TextBlock("".join(lines[cursor:start]))
        inline = tokens[index + 1]
        heading = "".join(
            child.content
            for child in inline.children or []
            if child.type in {"text", "code_inline", "softbreak", "hardbreak"}
        )
        yield TextBlock(heading, is_heading=True)
        cursor = end
    yield TextBlock("".join(lines[cursor:]))
