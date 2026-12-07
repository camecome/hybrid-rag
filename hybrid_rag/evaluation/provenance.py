import hashlib
import subprocess
from functools import lru_cache
from importlib.metadata import version
from pathlib import Path

from pydantic import BaseModel


class CodeVersion(BaseModel):
    package_version: str
    source_sha256: str
    git_commit: str | None
    git_dirty: bool | None
    dependencies: dict[str, str]


@lru_cache(maxsize=1)
def code_version() -> CodeVersion:
    root = Path(__file__).resolve().parents[1]
    digest = hashlib.sha256()
    for path in sorted(root.rglob("*")):
        relative = path.relative_to(root)
        if "tests" in relative.parts or path.suffix not in {".py", ".j2", ".jinja2", ".sql"}:
            continue
        digest.update(str(relative).encode() + b"\x00" + path.read_bytes() + b"\x00")
    commit, dirty = None, None
    if (root.parent / ".git").exists():
        try:
            commit = subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=root.parent, text=True, timeout=5
            ).strip()
            dirty = bool(
                subprocess.check_output(
                    ["git", "status", "--porcelain"], cwd=root.parent, text=True, timeout=5
                ).strip()
            )
        except (OSError, subprocess.SubprocessError):
            pass
    return CodeVersion(
        package_version=version("hybrid-rag"),
        source_sha256=digest.hexdigest(),
        git_commit=commit,
        git_dirty=dirty,
        dependencies={
            name: version(name)
            for name in ("tokenizers", "rank-bm25", "qdrant-client", "beautifulsoup4")
        },
    )
