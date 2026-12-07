import io

import pytest

from hybrid_rag.ingest.uploads import prepare_uploads

ARTICLE = (
    "<title>Python 3.15.2 documentation</title><nav>Navigation</nav>"
    '<main role="main"><h1>Unicode<a class="headerlink">¶</a></h1>'
    "<p>café и Python</p><pre>x = 1</pre></main><footer>Footer</footer>"
).encode()


def test_python_preparation_preserves_other_documents_and_relative_paths() -> None:
    note = b"A separate text document."
    generic_html = b"<html><body>Unrelated HTML document.</body></html>"
    files = [
        ("library/index.html", io.BytesIO(ARTICLE)),
        ("reference/index.html", io.BytesIO(ARTICLE)),
        ("search.html", io.BytesIO(ARTICLE)),
        ("redirect.html", io.BytesIO(b'<meta http-equiv="REFRESH">')),
        ("_sources/index.rst.txt", io.BytesIO(b"Duplicate source text")),
        ("_static/example.html", io.BytesIO(generic_html)),
        ("notes.txt", io.BytesIO(note)),
        ("other.html", io.BytesIO(generic_html)),
    ]
    prepared = {name: stream.read() for name, stream in prepare_uploads(files, 1000)}
    assert set(prepared) == {
        "library/index.html",
        "reference/index.html",
        "notes.txt",
        "other.html",
    }
    assert prepared["notes.txt"] == note and prepared["other.html"] == generic_html
    html = prepared["library/index.html"].decode()
    assert "café и Python" in html and "x = 1" in html
    assert all(text not in html for text in ("Navigation", "Footer", "¶"))
    assert all(not stream.closed for _, stream in files)


def test_generic_html_is_not_modified_or_filtered() -> None:
    content = b'<meta http-equiv="refresh"><p>A generic redirect page.</p>'
    files = [("_static/example.html", io.BytesIO(content))]
    assert [(name, stream.read()) for name, stream in prepare_uploads(files, 1000)] == [
        ("_static/example.html", content)
    ]


def test_html_size_limit_is_checked_before_cleaning() -> None:
    with pytest.raises(ValueError, match="exceeds"):
        list(prepare_uploads([("page.html", io.BytesIO(ARTICLE))], 100))
