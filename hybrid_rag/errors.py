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


class QueryTooLongError(ValueError):
    """Вопрос вместе с инструкциями не помещается во входной бюджет модели."""


class ContextBudgetError(ValueError):
    """В окне контекста не остаётся места для инструкций или фрагмента источника."""


class LLMServiceError(RuntimeError):
    """Ollama недоступен или вернул некорректный ответ."""


class LLMConfigurationError(LLMServiceError):
    """Шаблон сообщений или окно Ollama не согласованы с приложением."""


class EmbeddingInputError(ValueError):
    def __init__(self, message: str, code: str = "invalid_input") -> None:
        super().__init__(message)
        self.code = code
