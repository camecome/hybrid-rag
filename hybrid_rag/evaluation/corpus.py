import hashlib
import json
import re
import tempfile
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from typing import Literal
from zipfile import ZipFile

import fire
from bs4 import BeautifulSoup
from pydantic import BaseModel, Field

from hybrid_rag.storage.files import validate_filename

SECTIONS = {"tutorial", "library", "builtins", "reference", "howto", "faq", "using"}
ARCHIVE_URL = "https://docs.python.org/3/archives/python-3.15-docs-html.zip"
UTILITY_PAGES = {
    "404.html",
    "search.html",
    "py-modindex.html",
    "contents.html",
    "improve-page.html",
    "improve-page-nojs.html",
}


class CorpusDocument(BaseModel):
    name: str
    original_path: str
    url: str
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")


class CorpusManifest(BaseModel):
    python_version: str
    archive_url: str
    archive_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    prepared_at: str
    sections: list[str]
    preprocessing: str
    license: str
    documents: list[CorpusDocument] = Field(min_length=1)
    scope: Literal["evaluation", "all"] = "evaluation"


def load_corpus(folder: Path) -> CorpusManifest:
    manifest = CorpusManifest.model_validate_json((folder / "manifest.json").read_bytes())
    names = [item.name for item in manifest.documents]
    if len(set(names)) != len(names):
        raise ValueError("Duplicate document names in the corpus manifest.")
    for document in manifest.documents:
        validate_filename(document.name)
        if sha256(folder / "documents" / document.name) != document.sha256:
            raise ValueError(f"Document hash mismatch: {document.name}")
    return manifest


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def prepare_corpus(
    archive: str = "data/evaluation/python-docs-html.zip",
    output: str = "data/evaluation/corpus",
    all_sections: bool = False,
) -> str:
    """Extract Python manuals, retaining article content without navigation."""
    target = Path(output)
    if target.exists():
        raise ValueError(f"Output already exists: {target}. Choose a new directory.")
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as temporary:
        staging = Path(temporary) / "corpus"
        count, version = extract_corpus(Path(archive), staging, all_sections=all_sections)
        staging.rename(target)
    return f"Prepared {count} Python {version} pages in {target}"


def extract_corpus(
    archive: Path, target: Path, *, all_sections: bool = False
) -> tuple[int, str | None]:
    documents: list[dict[str, str]] = []
    version: str | None = None
    names: set[str] = set()
    sections: set[str] = set()
    with ZipFile(archive) as source:
        for member in sorted(source.namelist()):
            path = PurePosixPath(member)
            if len(path.parts) < 2 or path.suffix != ".html":
                continue
            if not all_sections and (
                len(path.parts) < 3 or path.parts[1] not in SECTIONS or path.name == "index.html"
            ):
                continue
            if all_sections and (path.name in UTILITY_PAGES or path.name.startswith("genindex")):
                continue
            if any(part in {".", ".."} for part in path.parts) or "\\" in member:
                raise ValueError("Invalid archive path.")
            soup = BeautifulSoup(source.read(member), "html.parser")
            if soup.find("meta", attrs={"http-equiv": re.compile("refresh", re.I)}):
                continue
            article = soup.select_one('[role="main"]')
            title = soup.title.get_text() if soup.title else ""
            match = re.search(r"Python ([\d.]+) documentation", title)
            if article is None or match is None:
                if all_sections:
                    continue
                raise ValueError(f"Missing Python article or version: {member}")
            if version is not None and version != match[1]:
                raise ValueError("The archive contains different Python versions.")
            version = match[1]
            for element in article.select(".headerlink, .viewcode-link, script, style"):
                element.decompose()
            if all_sections and not article.get_text(strip=True):
                continue
            relative = PurePosixPath(*path.parts[1:])
            name = "__".join(relative.parts)
            validate_filename(name)
            if name in names:
                raise ValueError(f"Duplicate prepared document name: {name}")
            names.add(name)
            sections.add(relative.parts[0] if len(relative.parts) > 1 else ".")
            folder = target / "documents"
            folder.mkdir(parents=True, exist_ok=True)
            cleaned = folder / name
            cleaned.write_text(f"<!doctype html><html><body>{article}</body></html>\n")
            documents.append(
                {
                    "name": name,
                    "original_path": str(relative),
                    "url": f"https://docs.python.org/{'.'.join(version.split('.')[:2])}/{relative}",
                    "sha256": sha256(cleaned),
                }
            )
    if not documents:
        raise ValueError("The archive contains no Python documentation pages.")
    manifest = {
        "python_version": version,
        "archive_url": ARCHIVE_URL,
        "archive_sha256": sha256(Path(archive)),
        "prepared_at": datetime.now(UTC).isoformat(),
        "sections": sorted(sections if all_sections else SECTIONS),
        "scope": "all" if all_sections else "evaluation",
        "preprocessing": (
            "all sections; main article only; exclude utility pages, redirects and empty articles"
            if all_sections
            else "main article only; remove permalinks; exclude index.html"
        ),
        "license": "https://docs.python.org/3/license.html",
        "documents": documents,
    }
    (target / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return len(documents), version


if __name__ == "__main__":
    fire.Fire(prepare_corpus)
