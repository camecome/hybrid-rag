import re


def tokenize(text: str) -> list[str]:
    """Tokenize documents and queries alike; preserve snake_case and split numpy.reshape."""
    return re.findall(r"\w+", text.casefold())
