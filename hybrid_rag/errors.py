class DocumentReadError(ValueError):
    """The document cannot be read or parsed by its loader."""


class UnsupportedDocumentError(DocumentReadError):
    pass


class EmptyDocumentError(DocumentReadError):
    pass


class EmbeddingServiceError(RuntimeError):
    """The embedding server is unavailable or returned an invalid response."""


class VectorStoreError(RuntimeError):
    """A Qdrant request failed."""


class IndexNotReadyError(RuntimeError):
    """No corpus version has been published."""


class IndexConsistencyError(RuntimeError):
    """Index data, cache, or settings do not match the corpus version."""


class QueryTooLongError(ValueError):
    """The question and instructions exceed the input token budget."""


class ContextBudgetError(ValueError):
    """The context window cannot fit the instructions or a source excerpt."""


class LLMServiceError(RuntimeError):
    """Ollama is unavailable or returned an invalid response."""


class LLMConfigurationError(LLMServiceError):
    """The Ollama message template or context window does not match the application."""


class EmbeddingInputError(ValueError):
    def __init__(self, message: str, code: str = "invalid_input") -> None:
        super().__init__(message)
        self.code = code
