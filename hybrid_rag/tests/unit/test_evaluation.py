import io
import json
from dataclasses import replace
from pathlib import Path
from zipfile import ZipFile, ZipInfo

import pytest
from pydantic import ValidationError

from hybrid_rag.evaluation.archive import save_archive
from hybrid_rag.evaluation.corpus import load_corpus, prepare_corpus
from hybrid_rag.evaluation.dataset import (
    Dataset,
    Evidence,
    Question,
    bind_evidence,
    is_relevant,
    write_review,
)
from hybrid_rag.models import Chunk
from hybrid_rag.settings import Settings


def small_dataset() -> Dataset:
    return Dataset(
        name="Fixture",
        python_version="3.15.2",
        archive_sha256="a" * 64,
        language="en",
        questions=[
            Question(
                id="q1",
                question="What is preserved?",
                answer="Local state.",
                evidence=[
                    Evidence(
                        source="guide.md",
                        quote="Local state is saved.",
                        url="https://example.test/guide#state",
                    )
                ],
            )
        ],
    )


def test_evidence_matches_exact_span_not_just_page_or_heading(tmp_path: Path) -> None:
    text = "Introduction.\n\nLocal\nstate is saved. More context."
    (tmp_path / "guide.md").write_text(f"# State\n{text}")
    gold = bind_evidence(small_dataset(), tmp_path)["q1"]
    assert len(gold) == 1 and gold[0].quote == "Local\nstate is saved."
    span = gold[0]
    chunk = Chunk("guide.md", span.quote, 0, span.start_char, span.end_char)
    assert is_relevant(chunk, gold)
    assert not is_relevant(replace(chunk, end_char=span.end_char - 1), gold)
    assert not is_relevant(replace(chunk, start_char=span.start_char + 1), gold)
    assert not is_relevant(replace(chunk, section_index=1), gold)
    assert not is_relevant(replace(chunk, source="different.md"), gold)
    assert not is_relevant(replace(chunk, text="Unrelated text with the same offsets."), gold)


@pytest.mark.parametrize("problem", ["missing_quote", "empty_quote", "path", "missing_file"])
def test_invalid_evidence_is_rejected_before_search(tmp_path: Path, problem: str) -> None:
    dataset = small_dataset()
    (tmp_path / "guide.md").write_text("Local state is saved.")
    evidence = dataset.questions[0].evidence[0]
    if problem == "missing_quote":
        evidence.quote = "An absent statement."
    elif problem == "empty_quote":
        evidence.quote = " \n"
    elif problem == "path":
        evidence.source = "../guide.md"
    else:
        evidence.source = "missing.md"
    with pytest.raises((ValueError, OSError)):
        bind_evidence(dataset, tmp_path)


def test_dataset_validation_and_readable_review(tmp_path: Path) -> None:
    dataset = small_dataset()
    path = tmp_path / "questions.json"
    path.write_text(dataset.model_dump_json())
    review = tmp_path / "review.md"
    write_review(path, review)
    assert "What is preserved?" in review.read_text()
    assert "> Local state is saved." in review.read_text()
    data = dataset.model_dump()
    data["questions"].append(data["questions"][0])
    with pytest.raises(ValidationError, match="unique"):
        Dataset.model_validate(data)
    question = dataset.questions[0].model_dump()
    question["question"] = "  "
    with pytest.raises(ValidationError, match="contain text"):
        Question.model_validate(question)


def test_corpus_preparation_excludes_navigation_indexes_and_redirects(tmp_path: Path) -> None:
    archive_path, target = tmp_path / "docs.zip", tmp_path / "corpus"
    article = (
        "<title>Guide — Python 3.15.2 documentation</title><body><nav>Navigation</nav>"
        '<div role="main"><h1>State<a class="headerlink">¶</a></h1>'
        "<p>Local state is saved.</p><pre>x = 1</pre></div><footer>Footer</footer></body>"
    )
    with ZipFile(archive_path, "w") as archive:
        archive.writestr("python-docs/tutorial/guide.html", article)
        archive.writestr("python-docs/builtins/functions.html", article)
        archive.writestr("python-docs/tutorial/index.html", article)
        archive.writestr("python-docs/whatsnew/3.15.html", article)
        archive.writestr(
            "python-docs/library/functions.html",
            '<meta http-equiv="refresh" content="0;url=elsewhere">',
        )
    assert "Prepared 2" in prepare_corpus(str(archive_path), str(target))
    manifest = load_corpus(target)
    assert len(manifest.documents) == 2
    contents = (target / "documents/tutorial__guide.html").read_text()
    assert "Local state is saved." in contents and "x = 1" in contents
    assert all(text not in contents for text in ("Navigation", "Footer", "¶"))
    with pytest.raises(ValueError, match="already exists"):
        prepare_corpus(str(archive_path), str(target))
    (target / "documents/tutorial__guide.html").write_text("changed")
    with pytest.raises(ValueError, match="hash mismatch"):
        load_corpus(target)


def test_bad_archive_leaves_no_partially_prepared_corpus(tmp_path: Path) -> None:
    archive_path, target = tmp_path / "bad.zip", tmp_path / "corpus"
    with ZipFile(archive_path, "w") as archive:
        archive.writestr("docs/tutorial/guide.html", "No article body")
    with pytest.raises(ValueError, match="Missing Python"):
        prepare_corpus(str(archive_path), str(target))
    assert not target.exists()


@pytest.mark.parametrize("problem", ["invalid", "empty", "path", "symlink", "oversized"])
def test_evaluation_archive_rejects_bad_inputs(tmp_path: Path, problem: str) -> None:
    stream = io.BytesIO()
    if problem == "invalid":
        stream.write(b"not a zip")
    else:
        with ZipFile(stream, "w") as archive:
            if problem != "empty":
                entry = ZipInfo("../guide.md" if problem == "path" else "guide.md")
                if problem == "symlink":
                    entry.external_attr = 0o120777 << 16
                archive.writestr(entry, b"x" * (11 if problem == "oversized" else 1))
    stream.seek(0)
    with pytest.raises(ValueError):
        save_archive(stream, Settings(data_dir=tmp_path, max_evaluation_bytes=10))


def test_committed_dataset_has_forty_varied_questions() -> None:
    path = Path(__file__).parents[2] / "evaluation/datasets/python_docs.json"
    dataset = Dataset.model_validate_json(path.read_bytes())
    assert len(dataset.questions) == 40
    assert {gold.source.split("__")[0] for q in dataset.questions for gold in q.evidence} == {
        "tutorial",
        "library",
        "reference",
        "howto",
        "faq",
        "using",
    }
    assert len(json.loads(path.read_text())["archive_sha256"]) == 64
