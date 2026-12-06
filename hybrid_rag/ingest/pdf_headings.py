import re
from dataclasses import dataclass

from hybrid_rag.config import PdfHeadingConfig


@dataclass(frozen=True)
class PdfLine:
    text: str
    page: int
    bbox: tuple[float, float, float, float]
    page_height: float
    font_size: float
    bold: bool
    italic: bool


def is_margin(line: PdfLine, config: PdfHeadingConfig) -> bool:
    return line.bbox[3] < line.page_height * config.margin_fraction or line.bbox[
        1
    ] > line.page_height * (1 - config.margin_fraction)


def margin_key(text: str) -> str:
    return re.sub(r"\d+", "#", " ".join(text.casefold().split()))


def is_page_number(text: str) -> bool:
    return bool(
        re.fullmatch(
            r"(?:page|стр\.?|страница)?\s*\d+(?:\s*(?:/|of|из)\s*\d+)?",
            text.strip(),
            re.I,
        )
    )


def is_pdf_heading(
    line: PdfLine,
    body_font_size: float,
    gap_before: float,
    gap_after: float,
    config: PdfHeadingConfig,
) -> bool:
    text = line.text.strip()
    if (
        not text
        or len(text) > config.max_chars
        or len(text.split()) > config.max_words
        or text.endswith((".", "!", "?", ";"))
    ):
        return False
    if line.font_size >= body_font_size * config.large_font_ratio:
        return True
    if line.bold and line.font_size >= body_font_size * config.bold_font_ratio:
        return True
    # Жирная строка основного размера требует также свободного места с обеих сторон.
    return (
        line.bold
        and not line.italic
        and line.font_size >= body_font_size
        and gap_before >= body_font_size
        and gap_after >= body_font_size * 0.4
    )
