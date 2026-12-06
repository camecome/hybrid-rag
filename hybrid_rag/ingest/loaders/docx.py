import re
from collections.abc import Iterator
from pathlib import Path
from zipfile import BadZipFile

from docx import Document
from docx.opc.exceptions import PackageNotFoundError
from docx.text.paragraph import Paragraph
from lxml.etree import XMLSyntaxError

from hybrid_rag.errors import DocumentReadError
from hybrid_rag.ingest.sections import TextBlock, build_sections
from hybrid_rag.models import Section


def load_docx(path: Path) -> Iterator[Section]:
    try:
        yield from build_sections(str(path), docx_blocks(path))
    except (PackageNotFoundError, BadZipFile, XMLSyntaxError, KeyError, ValueError) as error:
        raise DocumentReadError(f"Не удалось прочитать DOCX «{path.name}»: {error}") from error


def docx_blocks(path: Path) -> Iterator[TextBlock]:
    document = Document(str(path))
    for block in document.iter_inner_content():
        if isinstance(block, Paragraph):
            yield TextBlock(block.text, is_heading=is_heading(block))
        else:
            for row in block.rows:
                yield TextBlock(" | ".join(cell.text for cell in row.cells))


def is_heading(paragraph: Paragraph) -> bool:
    style = paragraph.style
    visited: set[str] = set()
    while style is not None and style.style_id not in visited:
        visited.add(style.style_id)
        name = style.name or ""
        if name.casefold() == "title" or re.fullmatch(r"(?:heading|заголовок)\s*[1-9]", name, re.I):
            return True
        style = style.base_style
    return False
