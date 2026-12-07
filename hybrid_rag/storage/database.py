import json
import sqlite3
from collections.abc import Iterator, Sequence
from contextlib import closing, contextmanager
from datetime import UTC, datetime
from importlib.resources import files
from pathlib import Path
from uuid import uuid4

from pydantic import TypeAdapter

from hybrid_rag.storage.models import (
    EvaluationOptions,
    IndexBuild,
    IndexProgress,
    IndexTask,
    StoredDocument,
)

documents_adapter = TypeAdapter(list[StoredDocument])


def now() -> str:
    return datetime.now(UTC).isoformat()


def read_task(row: sqlite3.Row) -> IndexTask:
    values = dict(row)
    values["files"] = [item.name for item in documents_adapter.validate_json(values.pop("uploads"))]
    if values.get("evaluation") is not None:
        values["evaluation"] = EvaluationOptions.model_validate_json(values["evaluation"])
    if "progress" in values:
        values["progress"] = IndexProgress.model_validate_json(values["progress"])
    return IndexTask.model_validate(values)


class Database:
    def __init__(self, path: Path) -> None:
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as connection:
            connection.executescript(files("hybrid_rag.storage").joinpath("schema.sql").read_text())
            connection.execute("BEGIN IMMEDIATE")
            columns = {row["name"] for row in connection.execute("PRAGMA table_info(tasks)")}
            if "evaluation" not in columns:
                connection.execute("ALTER TABLE tasks ADD COLUMN evaluation TEXT")
            if "progress" not in columns:
                connection.execute(
                    "ALTER TABLE tasks ADD COLUMN progress TEXT NOT NULL DEFAULT '{}'"
                )

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        with closing(sqlite3.connect(self.path, timeout=30)) as connection, connection:
            connection.row_factory = sqlite3.Row
            yield connection

    def enqueue(
        self, uploads: Sequence[StoredDocument], evaluation: EvaluationOptions | None = None
    ) -> IndexTask:
        if not uploads or len({item.name for item in uploads}) != len(uploads):
            raise ValueError("Upload at least one file with distinct filenames.")
        task_id, timestamp = uuid4().hex, now()
        with self.connect() as connection:
            connection.execute(
                "INSERT INTO tasks(id, status, uploads, created_at, updated_at, evaluation) "
                "VALUES(?,?,?,?,?,?)",
                (
                    task_id,
                    "queued",
                    json.dumps([item.model_dump() for item in uploads]),
                    timestamp,
                    timestamp,
                    evaluation.model_dump_json() if evaluation is not None else None,
                ),
            )
        return self.get_task(task_id)

    def get_task(self, task_id: str) -> IndexTask:
        with self.connect() as connection:
            row = connection.execute("SELECT * FROM tasks WHERE id = ?", (task_id,)).fetchone()
        if row is None:
            raise KeyError(task_id)
        return read_task(row)

    def list_tasks(self, limit: int = 50, offset: int = 0) -> list[IndexTask]:
        with self.connect() as connection:
            rows = connection.execute(
                "SELECT * FROM tasks ORDER BY rowid DESC LIMIT ? OFFSET ?", (limit, offset)
            ).fetchall()
        return [read_task(row) for row in rows]

    def unfinished(self) -> list[IndexTask]:
        with self.connect() as connection:
            rows = connection.execute("SELECT * FROM tasks WHERE status = 'running'").fetchall()
        return [read_task(row) for row in rows]

    def claim(self) -> IndexTask | None:
        with self.connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            if connection.execute("SELECT 1 FROM tasks WHERE status = 'running'").fetchone():
                return None
            row = connection.execute(
                "SELECT id FROM tasks WHERE status = 'queued' ORDER BY rowid LIMIT 1"
            ).fetchone()
            if row is None:
                return None
            task_id = str(row["id"])
            connection.execute(
                "UPDATE tasks SET status = 'running', target_version = ?, updated_at = ? "
                "WHERE id = ?",
                (uuid4().hex, now(), task_id),
            )
        return self.get_task(task_id)

    def uploads(self, task_id: str) -> list[StoredDocument]:
        with self.connect() as connection:
            row = connection.execute(
                "SELECT uploads FROM tasks WHERE id = ?", (task_id,)
            ).fetchone()
        if row is None:
            raise KeyError(task_id)
        return documents_adapter.validate_json(row["uploads"])

    def documents(self, version: str) -> list[StoredDocument]:
        with self.connect() as connection:
            rows = connection.execute(
                "SELECT name, sha256, path FROM documents WHERE corpus_version = ? ORDER BY name",
                (version,),
            ).fetchall()
        return [StoredDocument.model_validate(dict(row)) for row in rows]

    def save_manifest(self, version: str, documents: Sequence[StoredDocument]) -> None:
        with self.connect() as connection:
            connection.executemany(
                "INSERT INTO documents(corpus_version, name, sha256, path) VALUES(?,?,?,?)",
                [(version, item.name, item.sha256, item.path) for item in documents],
            )

    def save_build(self, version: str, build: IndexBuild) -> None:
        with self.connect() as connection:
            connection.execute(
                "INSERT INTO index_builds(corpus_version, metadata) VALUES(?, ?)",
                (version, build.model_dump_json()),
            )

    def build(self, version: str) -> IndexBuild:
        with self.connect() as connection:
            row = connection.execute(
                "SELECT metadata FROM index_builds WHERE corpus_version=?", (version,)
            ).fetchone()
        if row is None:
            raise KeyError(version)
        return IndexBuild.model_validate_json(row["metadata"])

    def was_published(self, version: str) -> bool:
        with self.connect() as connection:
            return (
                connection.execute(
                    "SELECT 1 FROM tasks WHERE status='succeeded' AND corpus_version=? LIMIT 1",
                    (version,),
                ).fetchone()
                is not None
            )

    def published_task(self, version: str) -> IndexTask:
        with self.connect() as connection:
            row = connection.execute(
                "SELECT * FROM tasks WHERE status='succeeded' AND corpus_version=? LIMIT 1",
                (version,),
            ).fetchone()
        if row is None:
            raise KeyError(version)
        return read_task(row)

    def update_progress(self, task_id: str, progress: IndexProgress) -> None:
        with self.connect() as connection:
            connection.execute(
                "UPDATE tasks SET progress=?, updated_at=? WHERE id=? AND status='running'",
                (progress.model_dump_json(), now(), task_id),
            )

    def succeed(self, task_id: str, version: str, chunk_count: int) -> None:
        document_count = len(self.documents(version))
        progress = IndexProgress(
            stage="completed",
            documents_total=document_count,
            documents_processed=document_count,
            chunks_indexed=chunk_count,
        )
        with self.connect() as connection:
            connection.execute(
                "UPDATE tasks SET status='succeeded', corpus_version=?, chunk_count=?, error=NULL, "
                "progress=?, updated_at=? WHERE id=? AND status='running'",
                (version, chunk_count, progress.model_dump_json(), now(), task_id),
            )

    def fail(self, task_id: str, error: str) -> None:
        with self.connect() as connection:
            connection.execute(
                "UPDATE tasks SET status='failed', error=?, updated_at=? "
                "WHERE id=? AND status='running'",
                (error, now(), task_id),
            )

    def record_error(self, task_id: str, error: str) -> None:
        with self.connect() as connection:
            connection.execute(
                "UPDATE tasks SET error=?, updated_at=? WHERE id=? AND status='running'",
                (error, now(), task_id),
            )
