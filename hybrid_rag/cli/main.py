from importlib.metadata import version

import fire

from hybrid_rag.logging_config import configure_logging


def show_version() -> str:
    """Show the installed hybrid-rag version."""
    return version("hybrid-rag")


def main() -> None:
    configure_logging()
    fire.Fire({"version": show_version})
