from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

import pytest
from docx import Document
from docx.enum.style import WD_STYLE_TYPE
from structlog.testing import capture_logs

from hybrid_rag.errors import DocumentReadError, EmptyDocumentError, UnsupportedDocumentError
from hybrid_rag.ingest.registry import load_document


@pytest.mark.parametrize("suffix", [".txt", ".TXT"])
def test_text_and_bom(tmp_path: Path, suffix: str) -> None:
    path = tmp_path / f"notes{suffix}"
    path.write_text("Первый абзац.\n\nВторой абзац.", encoding="utf-8-sig")
    sections = list(load_document(path))
    assert len(sections) == 1
    assert sections[0].text == "Первый абзац.\n\nВторой абзац."
    assert sections[0].heading is None
    assert sections[0].source == str(path)


def test_markdown_headings_and_code_blocks(tmp_path: Path) -> None:
    path = tmp_path / "guide.md"
    path.write_text(
        "Preamble\n\n# **First** `section`\n\nBody one\n\n"
        "```python\n# not a heading\nprint(1)\n```\n\n"
        "Second section\n--------------\n\nBody two\n",
        encoding="utf-8",
    )
    sections = list(load_document(path))
    assert [section.heading for section in sections] == [None, "First section", "Second section"]
    assert "# not a heading" in sections[1].text
    assert "Body two" == sections[2].text


def test_adjacent_markdown_headings_keep_parent_title(tmp_path: Path) -> None:
    path = tmp_path / "guide.md"
    path.write_text("# Parent\n## Child\nBody\n", encoding="utf-8")
    (section,) = load_document(path)
    assert section.heading == "Parent / Child"
    assert section.text == "Body"


def test_document_containing_only_heading_is_not_empty(tmp_path: Path) -> None:
    path = tmp_path / "guide.md"
    path.write_text("# Introduction", encoding="utf-8")
    (section,) = load_document(path)
    assert section.text == section.heading == "Introduction"


def test_html_extracts_nested_text_once_and_ignores_scripts(tmp_path: Path) -> None:
    path = tmp_path / "guide.html"
    path.write_text(
        "<html><head><title>Hidden title</title><style>hidden</style></head>"
        "<body><h1>Introduction</h1><div><p>First <b>paragraph</b>.</p>"
        "<p>Second paragraph.</p></div><script>hidden</script><!-- hidden -->"
        "<h2>Usage</h2><pre>  code()\n  more()</pre></body></html>",
        encoding="utf-8",
    )
    sections = list(load_document(path))
    assert [section.heading for section in sections] == ["Introduction", "Usage"]
    assert sections[0].text.count("First paragraph.") == 1
    assert "Second paragraph." in sections[0].text
    assert "hidden" not in " ".join(section.text.lower() for section in sections)
    assert sections[1].text.startswith("  code()")


def test_docx_styles_tables_and_order(tmp_path: Path) -> None:
    path = tmp_path / "guide.docx"
    document = Document()
    document.add_paragraph("Preamble")
    document.add_heading("Introduction", level=1)
    document.add_paragraph("Body one")
    table = document.add_table(rows=1, cols=2)
    table.cell(0, 0).text = "parameter"
    table.cell(0, 1).text = "value"
    style = document.styles.add_style("Custom heading", WD_STYLE_TYPE.PARAGRAPH)
    style.base_style = document.styles["Heading 2"]
    document.add_paragraph("Usage", style=style)
    document.add_paragraph("Body two")
    document.save(str(path))
    sections = list(load_document(path))
    assert [section.heading for section in sections] == [None, "Introduction", "Usage"]
    assert sections[1].text == "Body one\n\nparameter | value"
    assert sections[2].text == "Body two"


def test_html_table_cells_are_not_glued_together(tmp_path: Path) -> None:
    path = tmp_path / "table.html"
    path.write_text("<table><tr><td>parameter</td><td>value</td></tr></table>", encoding="utf-8")
    (section,) = load_document(path)
    assert section.text.split() == ["parameter", "value"]


def test_docx_bold_text_without_heading_style_is_body(tmp_path: Path) -> None:
    path = tmp_path / "guide.docx"
    document = Document()
    document.add_paragraph().add_run("Not a heading").bold = True
    document.add_paragraph("Body text")
    document.save(str(path))
    sections = list(load_document(path))
    assert len(sections) == 1
    assert sections[0].heading is None


@pytest.mark.parametrize("suffix,content", [(".txt", " \n"), (".md", "\t"), (".html", "<p> </p>")])
def test_empty_text_is_rejected(tmp_path: Path, suffix: str, content: str) -> None:
    path = tmp_path / f"empty{suffix}"
    path.write_text(content, encoding="utf-8")
    with pytest.raises(EmptyDocumentError, match="не найден текст"):
        list(load_document(path))


def test_empty_docx_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "empty.docx"
    Document().save(str(path))
    with pytest.raises(EmptyDocumentError):
        list(load_document(path))


@pytest.mark.parametrize("suffix", [".csv", ""])
def test_unsupported_format(tmp_path: Path, suffix: str) -> None:
    with pytest.raises(UnsupportedDocumentError, match="не поддержан"):
        list(load_document(tmp_path / f"data{suffix}"))


@pytest.mark.parametrize("suffix", [".txt", ".md", ".html", ".pdf", ".docx"])
def test_missing_file_has_readable_error(tmp_path: Path, suffix: str) -> None:
    with pytest.raises(DocumentReadError, match="missing"):
        list(load_document(tmp_path / f"missing{suffix}"))


def test_read_error_is_logged_and_not_returned_as_empty(tmp_path: Path) -> None:
    path = tmp_path / "secret.txt"
    with patch.object(Path, "open", side_effect=PermissionError("permission denied")):
        with capture_logs() as logs, pytest.raises(DocumentReadError):
            list(load_document(path))
    assert logs[-1]["event"] == "document_read_failed"
    assert logs[-1]["log_level"] == "error"
    assert logs[-1]["file"] == str(path)


def test_invalid_utf8_has_readable_error(tmp_path: Path) -> None:
    path = tmp_path / "broken.txt"
    path.write_bytes(b"\xff\xfe\xff")
    with pytest.raises(DocumentReadError, match="broken.txt"):
        list(load_document(path))


@pytest.mark.parametrize("suffix", [".pdf", ".docx"])
def test_corrupt_binary_document(tmp_path: Path, suffix: str) -> None:
    path = tmp_path / f"broken{suffix}"
    path.write_bytes(b"This is not a document")
    with pytest.raises(DocumentReadError, match="broken"):
        list(load_document(path))


def test_corrupt_xml_in_docx(tmp_path: Path) -> None:
    path = tmp_path / "broken.docx"
    with ZipFile(path, "w") as archive:
        archive.writestr("[Content_Types].xml", "<invalid")
    with pytest.raises(DocumentReadError):
        list(load_document(path))
