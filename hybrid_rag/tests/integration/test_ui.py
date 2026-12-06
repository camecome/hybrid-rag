import io
from pathlib import Path
from unittest.mock import patch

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
        next(button for button in app.button if button.label == "Спросить").click().run()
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
        assert any("Сначала загрузите" in item.value for item in app.info)
        app.text_area(key="question").input(" \n")
        next(button for button in app.button if button.label == "Спросить").click().run()
        assert app.error and not app.exception
        app.text_area(key="question").input("What is the answer?")
        next(button for button in app.button if button.label == "Спросить").click().run()
        assert app.error and not app.exception
