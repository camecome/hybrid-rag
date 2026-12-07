import io
import json
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

from streamlit.testing.v1 import AppTest
from tokenizers import Tokenizer

from hybrid_rag.cli.main import RagCLI
from hybrid_rag.client.api import ApiClient
from hybrid_rag.config import ChunkingConfig
from hybrid_rag.index.indexing import Indexer
from hybrid_rag.jobs.indexing import IndexJobs
from hybrid_rag.settings import Settings
from hybrid_rag.storage.database import Database
from hybrid_rag.ui.app import upload_documents

APP = Path(__file__).parents[2] / "ui/app.py"


def test_cli_upload_ui_question_and_shared_task(
    client: ApiClient, indexer: Indexer, tokenizer: Tokenizer, tmp_path: Path
) -> None:
    document = tmp_path / "numpy.md"
    document.write_text("numpy.reshape changes an array shape.")
    cli = RagCLI(client)
    cli.index(str(document))
    settings = Settings(data_dir=tmp_path / "state", chunking=ChunkingConfig(24, 3))
    jobs = IndexJobs(settings, Database(settings.data_dir / "state.sqlite3"), indexer, tokenizer)
    jobs.run_once()
    with (
        patch("hybrid_rag.client.api.ApiClient", return_value=client),
        patch("hybrid_rag.logging_config.configure_logging"),
    ):
        app = AppTest.from_file(str(APP), default_timeout=15).run()
        assert not app.exception
        assert "numpy.md" in str(app.dataframe[0].value)
        app.text_area(key="question").input("How can I reshape a numpy array?")
        next(button for button in app.button if button.label == "Ask").click().run()
        assert not app.exception and not app.error
        assert any("numpy.reshape" in item.value for item in app.markdown)
        assert any("numpy.md" in item.label for item in app.expander)


def test_ui_upload_cli_question(
    client: ApiClient, indexer: Indexer, tokenizer: Tokenizer, tmp_path: Path
) -> None:
    stream = io.BytesIO(b"numpy.reshape changes an array shape.")
    stream.read()
    with patch("hybrid_rag.ui.app.ApiClient", return_value=client):
        task = upload_documents([("numpy.md", stream)])
    assert task.status == "queued"
    settings = Settings(data_dir=tmp_path / "state", chunking=ChunkingConfig(24, 3))
    IndexJobs(
        settings, Database(settings.data_dir / "state.sqlite3"), indexer, tokenizer
    ).run_once()
    assert client.status(task.id).status == "succeeded"
    assert "numpy.reshape" in RagCLI(client).ask("How can I reshape a numpy array?")


def test_ui_empty_question_and_index_error(client: ApiClient) -> None:
    with (
        patch("hybrid_rag.client.api.ApiClient", return_value=client),
        patch("hybrid_rag.logging_config.configure_logging"),
    ):
        app = AppTest.from_file(str(APP), default_timeout=15).run()
        assert any("Upload documents" in item.value for item in app.info)
        app.text_area(key="question").input(" \n")
        next(button for button in app.button if button.label == "Ask").click().run()
        assert app.error and not app.exception
        app.text_area(key="question").input("What is the answer?")
        next(button for button in app.button if button.label == "Ask").click().run()
        assert app.error and not app.exception
        assert "The index is not ready" in app.error[0].value


def test_clear_selection_keeps_existing_tasks_and_question(client: ApiClient) -> None:
    task = client.upload([("existing.txt", io.BytesIO(b"Already uploaded."))])
    with (
        patch("hybrid_rag.client.api.ApiClient", return_value=client),
        patch("hybrid_rag.logging_config.configure_logging"),
    ):
        app = AppTest.from_file(str(APP)).run()
        app.file_uploader[0].set_value(
            [
                ("one.txt", b"One", "text/plain"),
                ("two.txt", b"Two", "text/plain"),
            ]
        ).run()
        app.text_area(key="question").input("Keep this question").run()
        next(
            button for button in app.button if button.label == "Clear selected files"
        ).click().run()
        assert not app.exception and not app.error
        assert app.file_uploader[0].value == []
        assert next(button for button in app.button if button.label == "Upload and index").disabled
        assert app.text_area(key="question").value == "Keep this question"
        assert client.tasks() == [task]
        app.file_uploader[0].set_value(("three.txt", b"Three", "text/plain")).run()
        next(button for button in app.button if button.label == "Upload and index").click().run()
        assert len(client.tasks()) == 2
        assert client.tasks()[0].files == ["three.txt"]


def test_folder_upload_matches_cli_and_prepares_python_docs(
    client: ApiClient,
    python_docs_archive: Path,
    tmp_path: Path,
    indexer: Indexer,
    tokenizer: Tokenizer,
) -> None:
    with ZipFile(python_docs_archive) as archive:
        archive.extractall(tmp_path / "unpacked")
        uploads = [(name, archive.read(name), "text/html") for name in archive.namelist()]
    cli_task = json.loads(RagCLI(client).index(str(tmp_path / "unpacked/python-docs")))
    with (
        patch("hybrid_rag.client.api.ApiClient", return_value=client),
        patch("hybrid_rag.logging_config.configure_logging"),
    ):
        app = AppTest.from_file(str(APP), default_timeout=15).run()
        app.radio(key="upload_mode").set_value("Folder").run()
        assert app.file_uploader[0].accept_directory
        app.file_uploader[0].set_value(uploads).run()
        next(button for button in app.button if button.label == "Upload and index").click().run()
        assert not app.exception and not app.error and app.success
    tasks = client.tasks()
    assert len(tasks) == 2
    assert (
        set(tasks[0].files)
        == set(cli_task["files"])
        == {
            "tutorial/guide.html",
            "c-api/guide.html",
            "whatsnew/3.15.html",
            "extending/guide.html",
            "glossary.html",
            "library/index.html",
        }
    )
    settings = Settings(data_dir=tmp_path / "state", chunking=ChunkingConfig(24, 3))
    database = Database(settings.data_dir / "state.sqlite3")
    jobs = IndexJobs(settings, database, indexer, tokenizer)
    for task in reversed(tasks):
        assert jobs.run_once()
        assert client.status(task.id).status == "succeeded"
        for document in database.uploads(task.id):
            text = (settings.data_dir / document.path).read_text()
            assert "Navigation" not in text and "Footer" not in text
