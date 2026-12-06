class DocumentReadError(ValueError):
    """Документ нельзя прочитать или разобрать выбранным загрузчиком."""


class UnsupportedDocumentError(DocumentReadError):
    pass


class EmptyDocumentError(DocumentReadError):
    pass
