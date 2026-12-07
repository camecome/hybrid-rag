import io
import json
from pathlib import Path
from unittest.mock import patch

import httpx
import pytest
from tokenizers import Tokenizer

from hybrid_rag.cli.main import RagCLI, document_paths, main, show_progress
from hybrid_rag.client.api import ApiClient, ApiError
from hybrid_rag.config import ChunkingConfig
from hybrid_rag.index.indexing import Indexer
from hybrid_rag.jobs.indexing import IndexJobs
from hybrid_rag.models import Chunk
from hybrid_rag.settings import Settings
from hybrid_rag.storage.database import Database


def test_cli_upload_and_shared_task_status(client: ApiClient, tmp_path: Path) -> None:
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "guide.md").write_text("Useful document text.")
    (docs / "ignored.png").write_bytes(b"not a document")
    cli = RagCLI(client)
    task = json.loads(cli.index(str(docs)))
    assert task["status"] == "queued" and task["files"] == ["guide.md"]
    assert json.loads(cli.status(task["id"])) == task
    assert json.loads(cli.status())[0] == task
    with pytest.raises(ValueError):
        cli.status(wait=True)


@pytest.mark.parametrize("count", [21, 1001])
def test_cli_uploads_whole_folder_in_one_task(
    client: ApiClient, tmp_path: Path, count: int
) -> None:
    docs = tmp_path / "docs"
    docs.mkdir()
    for index in range(count):
        folder = docs / str(index % 3)
        folder.mkdir(exist_ok=True)
        (folder / f"page-{index:04}.html").write_text("<p>Python documentation.</p>")

    task = json.loads(RagCLI(client).index(str(docs)))

    assert task["status"] == "queued"
    assert set(task["files"]) == {f"{index % 3}/page-{index:04}.html" for index in range(count)}
    assert len(client.tasks()) == 1
    assert client.status(task["id"]).files == task["files"]


def test_nested_names_survive_indexing_and_updates(
    client: ApiClient, indexer: Indexer, tokenizer: Tokenizer, tmp_path: Path
) -> None:
    docs = tmp_path / "docs"
    for name in ("library/index.html", "reference/index.html", "library__index.html"):
        path = docs / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"<p>Text for {name}.</p>")
    settings = Settings(data_dir=tmp_path / "state", chunking=ChunkingConfig(24, 3))
    database = Database(settings.data_dir / "state.sqlite3")
    jobs = IndexJobs(settings, database, indexer, tokenizer)
    cli = RagCLI(client)
    task = json.loads(cli.index(str(docs)))
    jobs.run_once()
    first = client.status(task["id"])
    assert first.status == "succeeded" and first.corpus_version is not None
    original = {doc.name: doc.sha256 for doc in database.documents(first.corpus_version)}
    assert len(original) == 3
    (docs / "library/index.html").write_text("<p>Updated library text.</p>")
    task = json.loads(cli.index(str(docs)))
    jobs.run_once()
    updated = client.status(task["id"])
    assert updated.status == "succeeded" and updated.corpus_version is not None
    current = {doc.name: doc.sha256 for doc in database.documents(updated.corpus_version)}
    assert current.keys() == original.keys()
    assert current["library/index.html"] != original["library/index.html"]
    assert current["reference/index.html"] == original["reference/index.html"]
    assert current["library__index.html"] == original["library__index.html"]


def test_python_docs_command_prepares_and_enqueues_one_task(
    client: ApiClient,
    python_docs_archive: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("RAG_DATA_DIR", str(tmp_path / "data"))
    task = json.loads(RagCLI(client).index_python_docs(archive=str(python_docs_archive)))
    assert task["status"] == "queued" and len(task["files"]) == 6
    assert "c-api__guide.html" in task["files"] and "whatsnew__3.15.html" in task["files"]
    assert len(client.tasks()) == 1
    assert (tmp_path / "data/python-docs/corpus/manifest.json").exists()


def test_python_docs_command_can_wait(
    client: ApiClient, python_docs_archive: Path, tmp_path: Path
) -> None:
    with patch.object(
        client, "wait", side_effect=lambda task_id, timeout, **kwargs: client.status(task_id)
    ) as wait:
        task = json.loads(
            RagCLI(client).index_python_docs(
                directory=str(tmp_path / "cache"),
                archive=str(python_docs_archive),
                wait=True,
                timeout=30,
            )
        )
    wait.assert_called_once_with(task["id"], 30, on_progress=show_progress)


def test_fire_exposes_python_docs_command(
    client: ApiClient, python_docs_archive: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    with (
        patch("hybrid_rag.cli.main.ApiClient", return_value=client),
        patch("hybrid_rag.cli.main.configure_logging"),
        patch(
            "sys.argv",
            [
                "rag",
                "index-python-docs",
                f"--archive={python_docs_archive}",
                f"--directory={tmp_path / 'cache'}",
            ],
        ),
    ):
        main()
    assert "c-api__guide.html" in capsys.readouterr().out


def test_cli_ask_includes_sources_and_version(
    client: ApiClient, indexer: Indexer, sample_chunks: list[Chunk]
) -> None:
    version = indexer.index_chunks(sample_chunks).version
    cli = RagCLI(client)
    text = cli.ask("numpy")
    assert "[1] numpy.md" in text and version in text
    result = client.search("numpy")
    source = json.loads(cli.source(result.hits[0].source_id, version))
    assert source["chunk"]["source"] == "numpy.md"


def test_api_errors_preserve_meaning(client: ApiClient) -> None:
    with pytest.raises(ApiError) as error:
        client.ask("question")
    assert error.value.code == "index_not_ready" and error.value.status == 409
    with pytest.raises(ApiError) as error:
        client.ask(" \n")
    assert error.value.code == "invalid_input" and error.value.status == 422
    with pytest.raises(ApiError) as error:
        client.status("unknown")
    assert error.value.status == 404
    with pytest.raises(ValueError):
        client.upload([])


@pytest.mark.parametrize("failure", ["timeout", "connection", "bad_json", "http_error"])
def test_client_transport_and_protocol_failures(failure: str) -> None:
    def respond(request: httpx.Request) -> httpx.Response:
        if failure == "timeout":
            raise httpx.ReadTimeout("slow", request=request)
        if failure == "connection":
            raise httpx.ConnectError("offline", request=request)
        return httpx.Response(200 if failure == "bad_json" else 502, content="bad response")

    with httpx.Client(transport=httpx.MockTransport(respond)) as http:
        with pytest.raises(ApiError):
            ApiClient(http_client=http).tasks()


@pytest.mark.parametrize("terminal", ["succeeded", "failed", "running"])
def test_wait_success_failure_and_deadline(terminal: str) -> None:
    payload = {
        "id": "task",
        "status": terminal,
        "files": ["doc.md"],
        "created_at": "now",
        "updated_at": "now",
        "error": "File has no text",
    }
    with httpx.Client(
        transport=httpx.MockTransport(lambda request: httpx.Response(200, json=payload))
    ) as http:
        client = ApiClient(http_client=http)
        with patch("hybrid_rag.client.api.time.monotonic", side_effect=[0, 10]):
            if terminal == "succeeded":
                assert client.wait("task", timeout=1).status == "succeeded"
            else:
                with pytest.raises(ApiError) as error:
                    client.wait("task", timeout=1)
                assert error.value.code == (
                    "indexing_failed" if terminal == "failed" else "wait_timeout"
                )
        with pytest.raises(ValueError):
            client.wait("task", timeout=0)


def test_file_stream_is_not_closed_by_upload(client: ApiClient) -> None:
    stream = io.BytesIO(b"document")
    assert client.upload([("note.txt", stream)]).status == "queued"
    assert not stream.closed


def test_cli_wait_prints_progress_before_completion(capsys: pytest.CaptureFixture[str]) -> None:
    payload = {
        "id": "task",
        "files": ["doc.md"],
        "created_at": "now",
        "updated_at": "now",
    }
    responses = iter(
        [
            dict(payload, status="queued"),
            dict(
                payload,
                status="running",
                progress={"stage": "indexing", "documents_total": 1, "chunks_indexed": 32},
            ),
            dict(
                payload,
                status="succeeded",
                chunk_count=40,
                progress={
                    "stage": "completed",
                    "documents_total": 1,
                    "documents_processed": 1,
                    "chunks_indexed": 40,
                },
            ),
        ]
    )
    observed_output: list[str] = []

    def respond(request: httpx.Request) -> httpx.Response:
        observed_output.append(capsys.readouterr().err)
        return httpx.Response(200, json=next(responses))

    with (
        httpx.Client(transport=httpx.MockTransport(respond)) as http,
        patch("hybrid_rag.client.api.time.sleep"),
    ):
        result = RagCLI(ApiClient(http_client=http)).status("task", wait=True)
    assert "Queued" in observed_output[1]
    assert "chunks indexed: 32" in observed_output[2]
    assert "Completed" in capsys.readouterr().err
    assert json.loads(result)["status"] == "succeeded"


def test_folder_validation(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="no supported"):
        document_paths(str(tmp_path))
    with pytest.raises(ValueError, match="does not exist"):
        document_paths(str(tmp_path / "missing"))
    (tmp_path / "same.txt").write_text("one")
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub/same.txt").write_text("two")
    assert len(document_paths(str(tmp_path))) == 2


def test_fire_command_dispatch(client: ApiClient, capsys: pytest.CaptureFixture[str]) -> None:
    with (
        patch("hybrid_rag.cli.main.ApiClient", return_value=client),
        patch("hybrid_rag.cli.main.configure_logging"),
        patch("sys.argv", ["rag", "version"]),
    ):
        main()
    assert RagCLI(client).version() in capsys.readouterr().out


def test_client_owns_session_and_validates_url() -> None:
    with pytest.raises(ValueError):
        ApiClient("file:///local")
    client = ApiClient()
    client.close()
    assert client._http.is_closed
