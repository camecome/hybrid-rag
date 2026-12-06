from dataclasses import dataclass


@dataclass(frozen=True)
class ChunkingConfig:
    max_tokens: int = 400
    overlap_tokens: int = 50
    model_max_tokens: int = 512
    tokenizer_name: str = "intfloat/multilingual-e5-small"

    def __post_init__(self) -> None:
        if not 0 < self.max_tokens <= self.model_max_tokens:
            raise ValueError("Размер чанка должен быть положительным и не превышать лимит модели.")
        if not 0 <= self.overlap_tokens < self.max_tokens:
            raise ValueError("Перекрытие должно быть неотрицательным и меньше размера чанка.")


@dataclass(frozen=True)
class PdfHeadingConfig:
    large_font_ratio: float = 1.25
    bold_font_ratio: float = 1.1
    max_chars: int = 120
    max_words: int = 16
    margin_fraction: float = 0.08
    repeated_page_fraction: float = 0.6
