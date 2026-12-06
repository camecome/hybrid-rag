class DocumentReadError(ValueError):
    """Документ нельзя прочитать или разобрать выбранным загрузчиком."""


class UnsupportedDocumentError(DocumentReadError):
    pass


class EmptyDocumentError(DocumentReadError):
    pass


class EmbeddingServiceError(RuntimeError):
    """HTTP-сервер эмбеддингов недоступен или вернул некорректный ответ."""


class VectorStoreError(RuntimeError):
    """Запрос к Qdrant завершился технической ошибкой."""


class IndexNotReadyError(RuntimeError):
    """Нет опубликованной версии корпуса."""


class IndexConsistencyError(RuntimeError):
    """Данные индекса, кеш или настройки не согласованы с версией корпуса."""
