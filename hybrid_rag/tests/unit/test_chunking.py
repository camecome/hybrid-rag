from collections.abc import Iterator
from itertools import pairwise

import pytest
from tokenizers import Tokenizer, models, pre_tokenizers

from hybrid_rag.config import ChunkingConfig
from hybrid_rag.ingest.chunking import chunk_sections, format_passage
from hybrid_rag.models import PageSpan, Section


def test_short_section_is_not_split(tokenizer: Tokenizer) -> None:
    section = Section("guide.md", "word0 word1", "Introduction")
    chunks = list(chunk_sections([section], tokenizer, ChunkingConfig(12, 2)))
    assert len(chunks) == 1
    assert chunks[0].text == section.text
    assert chunks[0].heading == "Introduction"
    assert (chunks[0].start_char, chunks[0].end_char) == (0, len(section.text))


@pytest.mark.parametrize("overlap", [0, 1, 3])
def test_overlap_and_complete_coverage(tokenizer: Tokenizer, overlap: int) -> None:
    section = Section("guide.txt", " ".join(f"word{index}" for index in range(30)))
    chunks = list(chunk_sections([section], tokenizer, ChunkingConfig(12, overlap)))
    assert len(chunks) > 1
    assert chunks[0].start_char == 0
    assert chunks[-1].end_char == len(section.text)
    for chunk in chunks:
        assert chunk.text == section.text[chunk.start_char : chunk.end_char]
        assert len(tokenizer.encode(format_passage(chunk.text, chunk.heading)).ids) <= 12
    for previous, current in pairwise(chunks):
        assert current.start_char > previous.start_char
        assert current.start_char <= previous.end_char
        if overlap:
            assert current.text.split()[:overlap] == previous.text.split()[-overlap:]
        else:
            assert current.start_char == previous.end_char


def test_overlap_never_crosses_sections(tokenizer: Tokenizer) -> None:
    sections = [
        Section("guide.md", " ".join(f"word{i}" for i in range(20)), "First"),
        Section("guide.md", "word100 word101", "Second"),
    ]
    chunks = list(chunk_sections(sections, tokenizer, ChunkingConfig(12, 2)))
    second = [chunk for chunk in chunks if chunk.section_index == 1]
    assert len(second) == 1
    assert second[0].text == sections[1].text
    assert second[0].start_char == 0
    assert second[0].heading == "Second"


def test_heading_and_special_tokens_use_chunk_budget(tokenizer: Tokenizer) -> None:
    body = " ".join(f"word{i}" for i in range(20))
    plain = list(chunk_sections([Section("a", body)], tokenizer, ChunkingConfig(12, 1)))
    titled = list(
        chunk_sections(
            [Section("a", body, "Several heading words")], tokenizer, ChunkingConfig(12, 1)
        )
    )
    assert len(titled[0].text.split()) < len(plain[0].text.split())
    for chunk in titled:
        assert len(tokenizer.encode(format_passage(chunk.text, chunk.heading)).ids) <= 12


def test_page_ranges_follow_chunk_offsets(tokenizer: Tokenizer) -> None:
    first, second = "word0 word1", "word2 word3"
    text = first + "\n\n" + second
    section = Section(
        "guide.pdf",
        text,
        pages=(PageSpan(2, 0, len(first)), PageSpan(3, len(first) + 2, len(text))),
    )
    whole = list(chunk_sections([section], tokenizer, ChunkingConfig(20, 0)))
    assert (whole[0].page_start, whole[0].page_end) == (2, 3)
    separate = list(chunk_sections([section], tokenizer, ChunkingConfig(6, 0)))
    assert [(chunk.page_start, chunk.page_end) for chunk in separate] == [(2, 2), (3, 3)]


def test_tokenizer_truncation_and_padding_do_not_hide_length(tokenizer: Tokenizer) -> None:
    tokenizer.enable_truncation(max_length=5)
    tokenizer.enable_padding(length=30)
    section = Section("a", " ".join(f"word{i}" for i in range(30)))
    chunks = list(chunk_sections([section], tokenizer, ChunkingConfig(12, 1)))
    assert len(chunks) > 1
    assert chunks[-1].end_char == len(section.text)
    assert tokenizer.truncation is not None
    assert tokenizer.padding is not None


def test_unicode_and_whitespace_are_preserved() -> None:
    vocabulary = {char: index for index, char in enumerate(pre_tokenizers.ByteLevel.alphabet())}
    tokenizer = Tokenizer(models.BPE(vocabulary, []))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    section = Section("a", "  Привет, мир!\n\n日本語 и е\u0301щё текст.  ")
    chunks = list(chunk_sections([section], tokenizer, ChunkingConfig(24, 2)))
    restored = ""
    end = 0
    for chunk in chunks:
        assert chunk.text == section.text[chunk.start_char : chunk.end_char]
        restored += section.text[max(end, chunk.start_char) : chunk.end_char]
        end = chunk.end_char
        assert len(tokenizer.encode(format_passage(chunk.text, None)).ids) <= 24
    assert restored == section.text


@pytest.mark.parametrize("max_tokens,overlap", [(0, 0), (513, 0), (10, -1), (10, 10)])
def test_invalid_chunk_config(max_tokens: int, overlap: int) -> None:
    with pytest.raises(ValueError):
        ChunkingConfig(max_tokens, overlap)


def test_heading_that_cannot_fit_is_rejected(tokenizer: Tokenizer) -> None:
    section = Section("a", "word0", "one two three four five six")
    with pytest.raises(ValueError, match="не помещается"):
        list(chunk_sections([section], tokenizer, ChunkingConfig(8, 0)))


def test_prefix_only_budget_does_not_produce_whitespace_chunks(tokenizer: Tokenizer) -> None:
    chunks = chunk_sections([Section("a", "   word0")], tokenizer, ChunkingConfig(4, 0))
    with pytest.raises(ValueError, match="не помещается"):
        next(chunks)


def test_overlap_that_prevents_progress_is_rejected(tokenizer: Tokenizer) -> None:
    section = Section("a", "word0 word1 word2 word3", "heading")
    with pytest.raises(ValueError, match="Перекрытие"):
        list(chunk_sections([section], tokenizer, ChunkingConfig(7, 3)))


def test_sections_are_consumed_lazily(tokenizer: Tokenizer) -> None:
    def sections() -> Iterator[Section]:
        yield Section("a", "word0")
        raise RuntimeError("The next section has not been requested")

    chunks = chunk_sections(sections(), tokenizer)
    assert next(chunks).text == "word0"


def test_empty_sections_are_skipped(tokenizer: Tokenizer) -> None:
    assert list(chunk_sections([Section("a", " \n\t")], tokenizer)) == []
