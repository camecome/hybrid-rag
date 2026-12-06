from importlib.metadata import version

import fire

from hybrid_rag.logging_config import configure_logging


def show_version() -> str:
    """Показать версию установленного пакета hybrid-rag."""
    return version("hybrid-rag")


def main() -> None:
    configure_logging()
    fire.Fire({"version": show_version})
