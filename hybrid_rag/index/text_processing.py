import re


def tokenize(text: str) -> list[str]:
    """Одинаковая обработка корпуса и запросов; сохраняет snake_case, разделяет numpy.reshape."""
    return re.findall(r"\w+", text.casefold())
