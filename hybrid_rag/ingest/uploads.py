import re
from collections.abc import Iterator, Sequence
from io import BytesIO
from pathlib import PurePosixPath
from typing import BinaryIO

from bs4 import BeautifulSoup
from bs4.filter import SoupStrainer

from hybrid_rag.ingest.python_html import PYTHON_VERSION, UTILITY_PAGES, clean_article


def contains_python_docs(files: Sequence[tuple[str, BinaryIO]]) -> bool:
    for name, stream in files:
        if PurePosixPath(name).suffix.lower() not in {".html", ".htm"}:
            continue
        # Official Python pages identify the version in the title near the start of the file.
        title = BeautifulSoup(
            stream.read(65536),
            "html.parser",
            from_encoding="utf-8",
            parse_only=SoupStrainer("title"),
        )
        stream.seek(0)
        if PYTHON_VERSION.search(title.get_text()):
            return True
    return False


def prepare_uploads(
    files: Sequence[tuple[str, BinaryIO]], max_bytes: int
) -> Iterator[tuple[str, BinaryIO]]:
    """Clean Python HTML pages; yielded streams are valid until the next iteration."""
    python_docs = contains_python_docs(files)
    if not python_docs:
        yield from files
        return
    for name, stream in files:
        path = PurePosixPath(name)
        if any(part in {"_static", "_sources"} for part in path.parts[:-1]):
            continue
        if path.suffix.lower() not in {".html", ".htm"}:
            yield name, stream
            continue
        content = stream.read(max_bytes + 1)
        stream.seek(0)
        if len(content) > max_bytes:
            raise ValueError(f"File {name} exceeds the {max_bytes}-byte limit.")
        soup = BeautifulSoup(content, "html.parser", from_encoding="utf-8")
        if soup.find("meta", attrs={"http-equiv": re.compile("refresh", re.I)}):
            continue
        title = soup.title.get_text() if soup.title else ""
        if not PYTHON_VERSION.search(title):
            yield name, stream
            continue
        if path.name in UTILITY_PAGES or path.name.startswith("genindex"):
            continue
        article = clean_article(soup)
        if article is None or not article.get_text(strip=True):
            continue
        cleaned = f"<!doctype html><html><body>{article}</body></html>\n".encode()
        with BytesIO(cleaned) as prepared:
            yield name, prepared
