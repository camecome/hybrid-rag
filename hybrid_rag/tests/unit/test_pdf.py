from dataclasses import replace
from pathlib import Path

import pymupdf
import pytest
from pymupdf.mupdf import PDF_ENCRYPT_AES_256

from hybrid_rag.config import PdfHeadingConfig
from hybrid_rag.errors import DocumentReadError, EmptyDocumentError
from hybrid_rag.ingest.loaders.pdf import extract_lines
from hybrid_rag.ingest.pdf_headings import PdfLine, is_pdf_heading
from hybrid_rag.ingest.registry import load_document


def test_pdf_sections_continue_across_pages(pdf_path: Path) -> None:
    sections = list(load_document(pdf_path))
    assert [section.heading for section in sections] == ["First section", "Second section"]
    assert {span.page for span in sections[0].pages} == {1, 2}
    assert {span.page for span in sections[1].pages} == {3}
    assert "page 2" in sections[0].text
    text = " ".join(section.text for section in sections)
    assert "Course notes" not in text
    assert "Page 1" not in text
    for section in sections:
        for span in section.pages:
            assert f"page {span.page}" in section.text[span.start : span.end]


def test_pdf_exposes_coordinates_and_font_features(pdf_path: Path) -> None:
    with pymupdf.open(str(pdf_path)) as document:
        lines = extract_lines(document.load_page(0))
    title = next(line for line in lines if line.text == "First section")
    body = next(line for line in lines if line.text.startswith("Body text"))
    assert title.font_size == 18
    assert title.bold
    assert not body.bold
    assert title.bbox[1] < body.bbox[1]
    assert title.page == 1


def test_pdf_without_confident_headings_still_loads(tmp_path: Path) -> None:
    path = tmp_path / "plain.pdf"
    with pymupdf.open() as document:
        page = document.new_page()
        page.insert_text((72, 100), "First paragraph without a heading.", fontsize=11)
        page.insert_text((72, 140), "Second paragraph without a heading.", fontsize=11)
        document.save(path)
    sections = list(load_document(path))
    assert len(sections) == 1
    assert sections[0].heading is None
    assert "First paragraph" in sections[0].text
    assert "Second paragraph" in sections[0].text


def test_pdf_bold_heading_with_body_size_uses_spacing(tmp_path: Path) -> None:
    path = tmp_path / "bold.pdf"
    with pymupdf.open() as document:
        page = document.new_page()
        page.insert_text((72, 100), "Introduction", fontsize=11, fontname="hebo")
        for row in range(5):
            page.insert_text((72, 150 + 20 * row), "Body paragraph with regular font.", fontsize=11)
        document.save(path)
    (section,) = load_document(path)
    assert section.heading == "Introduction"


@pytest.mark.parametrize("empty_file", [False, True])
def test_pdf_without_text_is_rejected(tmp_path: Path, empty_file: bool) -> None:
    path = tmp_path / "empty.pdf"
    if empty_file:
        path.write_bytes(b"")
        expected = DocumentReadError
    else:
        with pymupdf.open() as document:
            document.new_page()
            document.save(path)
        expected = EmptyDocumentError
    with pytest.raises(expected):
        list(load_document(path))


def test_password_protected_pdf(tmp_path: Path) -> None:
    path = tmp_path / "private.pdf"
    with pymupdf.open() as document:
        document.new_page().insert_text((72, 100), "Private content")
        document.save(path, encryption=PDF_ENCRYPT_AES_256, owner_pw="owner", user_pw="reader")
    with pytest.raises(DocumentReadError, match="password-protected"):
        list(load_document(path))


@pytest.mark.parametrize(
    "size,bold,italic,text,gap,expected",
    [
        (18.0, False, False, "Large heading", 1.0, True),
        (13.5, True, False, "Bold heading", 1.0, True),
        (12.0, True, False, "Spaced heading", 20.0, True),
        (12.0, True, False, "Emphasized words", 1.0, False),
        (12.0, True, True, "Emphasized words", 20.0, False),
        (12.0, False, False, "Normal line", 20.0, False),
        (18.0, True, False, "A sentence ends here.", 20.0, False),
        (18.0, True, False, "word " * 30, 20.0, False),
        (18.0, True, False, "", 20.0, False),
    ],
)
def test_heading_requires_typographic_evidence(
    size: float, bold: bool, italic: bool, text: str, gap: float, expected: bool
) -> None:
    line = PdfLine(text, 1, (72.0, 100.0, 200.0, 120.0), 842.0, size, bold, italic)
    assert is_pdf_heading(line, 12.0, gap, gap, PdfHeadingConfig()) is expected
    if expected:
        assert not is_pdf_heading(replace(line, text="x" * 121), 12, gap, gap, PdfHeadingConfig())
