import json
from collections.abc import Iterator
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

import httpx
import pytest

from hybrid_rag.evaluation.corpus import ARCHIVE_URL, load_corpus, prepare_corpus
from hybrid_rag.ingest.python_docs import download_archive, prepare_python_docs


def test_all_sections_include_root_articles_and_exclude_utility_pages(
    python_docs_archive: Path, tmp_path: Path
) -> None:
    output = tmp_path / "corpus"
    prepare_corpus(str(python_docs_archive), str(output), all_sections=True)
    manifest = load_corpus(output)
    assert manifest.scope == "all"
    assert {document.name for document in manifest.documents} == {
        "tutorial__guide.html",
        "c-api__guide.html",
        "whatsnew__3.15.html",
        "extending__guide.html",
        "glossary.html",
        "library__index.html",
    }
    article = (output / "documents/c-api__guide.html").read_text()
    assert "café" in article and "x = 1" in article
    assert all(value not in article for value in ("Navigation", "Footer", "¶"))


def test_download_and_preparation_are_cached_and_verified(
    python_docs_archive: Path, tmp_path: Path
) -> None:
    requests: list[httpx.Request] = []

    def respond(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200, content=python_docs_archive.read_bytes())

    directory = tmp_path / "cache"
    with (
        httpx.Client(transport=httpx.MockTransport(respond)) as http,
        patch("hybrid_rag.ingest.python_docs.httpx.stream", side_effect=http.stream),
    ):
        paths = prepare_python_docs(directory)
        timestamp = (directory / "corpus/manifest.json").stat().st_mtime_ns
        assert prepare_python_docs(directory) == paths
        assert (directory / "corpus/manifest.json").stat().st_mtime_ns == timestamp
    assert len(requests) == 1 and str(requests[0].url) == ARCHIVE_URL
    assert len(paths) == 6
    assert (directory / "python-docs.zip").read_bytes() == python_docs_archive.read_bytes()
    paths[0].write_text("Modified document")
    with pytest.raises(ValueError, match="hash mismatch"):
        prepare_python_docs(directory)


class InterruptedDownload(httpx.SyncByteStream):
    def __iter__(self) -> Iterator[bytes]:
        yield b"partial ZIP"
        raise httpx.ReadError("Download interrupted")


@pytest.mark.parametrize("failure", ["http", "invalid_zip", "interrupted"])
def test_failed_download_leaves_no_cached_archive(tmp_path: Path, failure: str) -> None:
    def respond(request: httpx.Request) -> httpx.Response:
        if failure == "interrupted":
            return httpx.Response(200, stream=InterruptedDownload())
        return httpx.Response(503 if failure == "http" else 200, content=b"Not a ZIP")

    target = tmp_path / "python-docs.zip"
    with (
        httpx.Client(transport=httpx.MockTransport(respond)) as http,
        patch("hybrid_rag.ingest.python_docs.httpx.stream", side_effect=http.stream),
        pytest.raises(ValueError, match="Could not download"),
    ):
        download_archive(target)
    assert not target.exists()
    assert not list(tmp_path.glob("*.part"))


def test_changed_archive_does_not_replace_prepared_corpus(
    python_docs_archive: Path, tmp_path: Path
) -> None:
    directory = tmp_path / "cache"
    paths = prepare_python_docs(directory, python_docs_archive)
    original = paths[0].read_bytes()
    with ZipFile(python_docs_archive, "a") as archive:
        archive.writestr("new-file.txt", "Changed archive")
    with pytest.raises(ValueError, match="archive changed"):
        prepare_python_docs(directory, python_docs_archive)
    assert paths[0].read_bytes() == original


def test_incomplete_cached_scope_is_rejected(python_docs_archive: Path, tmp_path: Path) -> None:
    directory = tmp_path / "cache"
    prepare_python_docs(directory, python_docs_archive)
    path = directory / "corpus/manifest.json"
    manifest = json.loads(path.read_text())
    manifest["scope"] = "evaluation"
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="not complete"):
        prepare_python_docs(directory, python_docs_archive)


@pytest.mark.parametrize("problem", ["collision", "unsafe_path", "invalid_zip"])
def test_bad_archive_never_publishes_partial_corpus(tmp_path: Path, problem: str) -> None:
    archive_path = tmp_path / "docs.zip"
    if problem == "invalid_zip":
        archive_path.write_bytes(b"not a ZIP")
    else:
        article = '<title>Python 3.15.2 documentation</title><main role="main">Text</main>'
        with ZipFile(archive_path, "w") as archive:
            archive.writestr("docs/library/a__b.html", article)
            archive.writestr(
                "docs/library/a/b.html" if problem == "collision" else "docs/c-api/../x.html",
                article,
            )
    directory = tmp_path / "cache"
    with pytest.raises(ValueError):
        prepare_python_docs(directory, archive_path)
    assert not (directory / "corpus").exists()
