from collections.abc import Iterator
from pathlib import Path

from hybrid_rag.models import Section


def load_text(path: Path) -> Iterator[Section]:
    with path.open(encoding="utf-8-sig") as stream:
        text = stream.read()
    if text.strip():
        yield Section(str(path), text)
