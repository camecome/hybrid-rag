from bisect import bisect_right
from collections.abc import Iterable, Iterator

from tokenizers import Tokenizer

from hybrid_rag.config import ChunkingConfig
from hybrid_rag.models import Chunk, Section


def format_passage(text: str, heading: str | None) -> str:
    """Единый текст для подсчёта токенов и будущего запроса к серверу E5."""
    return f"passage: {heading}\n{text}" if heading else f"passage: {text}"


def fitting_end(
    section: Section,
    start: int,
    boundaries: list[int],
    tokenizer: Tokenizer,
    max_tokens: int,
) -> int:
    low = bisect_right(boundaries, start)
    high = min(len(boundaries) - 1, low + max_tokens - 1)
    best = start
    while low <= high:
        middle = (low + high) // 2
        end = boundaries[middle]
        passage = format_passage(section.text[start:end], section.heading)
        if len(tokenizer.encode(passage).ids) <= max_tokens:
            best = end
            low = middle + 1
        else:
            high = middle - 1
    if best == start or not section.text[start:best].strip():
        raise ValueError(
            "В лимит чанка не помещается текст вместе с заголовком и префиксом E5. "
            "Увеличьте размер чанка или сократите заголовок."
        )
    return best


def chunk_sections(
    sections: Iterable[Section],
    tokenizer: Tokenizer,
    config: ChunkingConfig | None = None,
) -> Iterator[Chunk]:
    """Лимит включает passage:, заголовок и специальные токены; смещения — внутри Section.text."""
    config = config or ChunkingConfig()
    # Настройки общего токенизатора не меняем; усечение скрыло бы превышение лимита.
    tokenizer = Tokenizer.from_str(tokenizer.to_str())
    tokenizer.no_truncation()
    tokenizer.no_padding()
    for section_index, section in enumerate(sections):
        if not section.text.strip():
            continue
        offsets = tokenizer.encode(section.text, add_special_tokens=False).offsets
        # Несколько токенов могут соответствовать одному символу Unicode.
        boundaries = sorted({offset[0] for offset in offsets} | {0, len(section.text)})
        start = 0
        while start < len(section.text):
            end = fitting_end(section, start, boundaries, tokenizer, config.max_tokens)
            text = section.text[start:end]
            pages = [span.page for span in section.pages if span.start < end and span.end > start]
            yield Chunk(
                source=section.source,
                text=text,
                section_index=section_index,
                start_char=start,
                end_char=end,
                heading=section.heading,
                page_start=min(pages) if pages else None,
                page_end=max(pages) if pages else None,
            )
            if end == len(section.text):
                break
            if config.overlap_tokens == 0:
                start = end
                continue
            chunk_offsets = tokenizer.encode(text, add_special_tokens=False).offsets
            if len(chunk_offsets) <= config.overlap_tokens:
                raise ValueError("Перекрытие не оставляет места для нового текста; уменьшите его.")
            next_start = start + chunk_offsets[-config.overlap_tokens][0]
            if next_start <= start:
                raise ValueError("Перекрытие не позволяет продвинуться по тексту; уменьшите его.")
            start = next_start
