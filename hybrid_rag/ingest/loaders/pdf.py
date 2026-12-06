import math
from collections import Counter, defaultdict
from collections.abc import Iterator
from pathlib import Path
from typing import TypedDict, cast

import pymupdf

from hybrid_rag.config import PdfHeadingConfig
from hybrid_rag.errors import DocumentReadError
from hybrid_rag.ingest.pdf_headings import (
    PdfLine,
    is_margin,
    is_page_number,
    is_pdf_heading,
    margin_key,
)
from hybrid_rag.ingest.sections import TextBlock, build_sections
from hybrid_rag.models import Section


class _Span(TypedDict):
    text: str
    size: float
    flags: int


class _Line(TypedDict):
    spans: list[_Span]
    bbox: tuple[float, float, float, float]


class _Block(TypedDict):
    type: int
    lines: list[_Line]


class _PageText(TypedDict):
    blocks: list[_Block]


def extract_lines(page: pymupdf.Page) -> list[PdfLine]:
    # Данные изображений не нужны: их извлечение резко увеличивает расход памяти.
    flags = pymupdf.TEXTFLAGS_DICT & ~pymupdf.TEXT_PRESERVE_IMAGES
    data = cast(_PageText, page.get_text("dict", flags=flags, sort=True))
    lines: list[PdfLine] = []
    for block in data["blocks"]:
        if block["type"] != 0:
            continue
        for line in block["lines"]:
            spans = [span for span in line["spans"] if span["text"].strip()]
            if not spans:
                continue
            font_weights: Counter[float] = Counter()
            bold_chars = italic_chars = total_chars = 0
            for span in spans:
                length = len(span["text"])
                font_weights[round(span["size"], 1)] += length
                total_chars += length
                bold_chars += length if span["flags"] & 16 else 0
                italic_chars += length if span["flags"] & 2 else 0
            lines.append(
                PdfLine(
                    text="".join(span["text"] for span in line["spans"]).strip(),
                    page=page.number + 1,
                    bbox=line["bbox"],
                    page_height=page.rect.height,
                    font_size=font_weights.most_common(1)[0][0],
                    bold=bold_chars > total_chars / 2,
                    italic=italic_chars > total_chars / 2,
                )
            )
    return lines


def inspect_layout(document: pymupdf.Document, config: PdfHeadingConfig) -> tuple[float, set[str]]:
    fonts: Counter[float] = Counter()
    all_fonts: Counter[float] = Counter()
    margins: dict[str, set[int]] = defaultdict(set)
    for page_index in range(len(document)):
        page = document.load_page(page_index)
        for line in extract_lines(page):
            all_fonts[line.font_size] += len(line.text)
            if is_margin(line, config):
                margins[margin_key(line.text)].add(line.page)
            else:
                fonts[line.font_size] += len(line.text)
    fonts = fonts or all_fonts
    body_font = fonts.most_common(1)[0][0] if fonts else 12.0
    min_pages = max(2, math.ceil(len(document) * config.repeated_page_fraction))
    repeated = {text for text, pages in margins.items() if len(pages) >= min_pages}
    return body_font, repeated


def pdf_blocks(document: pymupdf.Document, config: PdfHeadingConfig) -> Iterator[TextBlock]:
    # Первый проход хранит статистику, второй выдаёт текст, не накапливая весь PDF.
    body_font, repeated = inspect_layout(document, config)
    for page_index in range(len(document)):
        page = document.load_page(page_index)
        lines = [
            line
            for line in extract_lines(page)
            if not (
                is_margin(line, config)
                and (margin_key(line.text) in repeated or is_page_number(line.text))
            )
        ]
        for index, line in enumerate(lines):
            gap_before = line.bbox[1] - lines[index - 1].bbox[3] if index else body_font
            gap_after = (
                lines[index + 1].bbox[1] - line.bbox[3] if index + 1 < len(lines) else body_font
            )
            yield TextBlock(
                text=line.text,
                page=line.page,
                is_heading=is_pdf_heading(line, body_font, gap_before, gap_after, config),
            )


def load_pdf(path: Path, config: PdfHeadingConfig | None = None) -> Iterator[Section]:
    config = config or PdfHeadingConfig()
    try:
        with pymupdf.open(str(path)) as document:
            if document.needs_pass:
                raise DocumentReadError(f"PDF «{path.name}» защищён паролем.")
            if not document.is_pdf:
                raise DocumentReadError(f"Файл «{path.name}» не является PDF.")
            yield from build_sections(str(path), pdf_blocks(document, config))
    except (pymupdf.FileDataError, RuntimeError) as error:
        raise DocumentReadError(f"Не удалось прочитать PDF «{path.name}»: {error}") from error
