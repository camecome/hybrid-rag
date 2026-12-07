from collections.abc import Callable
from dataclasses import replace

import pytest
from tokenizers import Tokenizer

from hybrid_rag.config import QwenConfig
from hybrid_rag.errors import ContextBudgetError, QueryTooLongError
from hybrid_rag.models import ChatMessage, Chunk, SearchHit
from hybrid_rag.rag.context import ContextBuilder
from hybrid_rag.rag.prompt import REFUSAL_TEXT, build_messages, render_chatml


def test_chatml_includes_roles_separators_and_generation_prefix() -> None:
    messages = (ChatMessage("system", "Правила"), ChatMessage("user", "Вопрос"))
    assert render_chatml(messages) == (
        "<|im_start|>system\nПравила<|im_end|>\n"
        "<|im_start|>user\nВопрос<|im_end|>\n<|im_start|>assistant\n"
    )


def test_prompt_preserves_question_sources_and_literal_jinja(
    context: ContextBuilder,
    search_hits: list[SearchHit],
) -> None:
    query = 'Что значит {{ 7 * 7 }} и <tag> & "quote"?'
    prompt = context.build(query, search_hits)
    assert query in prompt.messages[1].content
    assert REFUSAL_TEXT in prompt.messages[0].content
    assert "Do not use knowledge" in prompt.messages[0].content
    assert "[1]" in prompt.messages[1].content
    heading = search_hits[0].chunk.heading
    assert heading is not None and heading in prompt.messages[1].content
    assert [source.source_id for source in prompt.sources] == [hit.source_id for hit in search_hits]
    assert all(not source.truncated for source in prompt.sources)
    assert prompt.token_count + context.config.max_answer_tokens <= context.config.context_window


def test_exact_budget_keeps_first_chunk_and_drops_lower_ranked(
    context: ContextBuilder,
    search_hits: list[SearchHit],
    qwen_tokenizer: Tokenizer,
) -> None:
    first = context.build("question", search_hits[:1])
    config = replace(
        context.config, context_window=first.token_count + context.config.max_answer_tokens
    )
    prompt = ContextBuilder(qwen_tokenizer, config).build("question", search_hits)
    assert prompt.token_count == config.input_budget
    assert len(prompt.sources) == 1
    assert prompt.sources[0].source_id == search_hits[0].source_id
    assert not prompt.sources[0].truncated
    assert "[2]" not in prompt.messages[1].content


def test_oversized_first_chunk_keeps_exact_unicode_prefix_and_source(
    context: ContextBuilder,
    qwen_tokenizer: Tokenizer,
) -> None:
    text = "ёж🙂漢字 источник " * 100
    chunk = Chunk("unicode.pdf", text, 4, 37, 37 + len(text), "Раздел", 2, 4)
    hit = SearchHit("stable-id", chunk, 0.9)
    base = context.build("Вопрос", []).token_count
    config = replace(context.config, context_window=base + 150 + context.config.max_answer_tokens)
    prompt = ContextBuilder(qwen_tokenizer, config).build("Вопрос", [hit])
    source = prompt.sources[0]
    assert source.truncated and source.text.strip()
    assert source.text == text[: source.end_char - 37]
    assert source.start_char == 37
    assert source.chunk is chunk and source.source_id == "stable-id"
    assert (source.chunk.page_start, source.chunk.page_end) == (2, 4)
    assert "�" not in source.text
    assert prompt.token_count <= config.input_budget


def test_no_fragment_fits_is_not_treated_as_missing_information(
    context: ContextBuilder,
    search_hits: list[SearchHit],
    qwen_tokenizer: Tokenizer,
) -> None:
    count = context.build("q", []).token_count
    config = replace(context.config, context_window=count + context.config.max_answer_tokens)
    with pytest.raises(ContextBudgetError, match="source excerpt"):
        ContextBuilder(qwen_tokenizer, config).build("q", search_hits)


@pytest.mark.parametrize("query", ["", " ", "\t\n"])
def test_blank_questions(context: ContextBuilder, query: str) -> None:
    with pytest.raises(ValueError, match="non-whitespace"):
        context.build(query, [])


def test_question_budget_counts_chat_template(
    context: ContextBuilder, qwen_tokenizer: Tokenizer
) -> None:
    query = "q" * 500
    count = context.build(query, []).token_count
    fitting = replace(context.config, context_window=count + context.config.max_answer_tokens)
    assert ContextBuilder(qwen_tokenizer, fitting).validate_query(query) == query
    with pytest.raises(QueryTooLongError, match="shorten"):
        ContextBuilder(
            qwen_tokenizer, replace(fitting, context_window=fitting.context_window - 1)
        ).build(query, [])


def test_tokenizer_truncation_and_padding_do_not_hide_overflow(
    qwen_tokenizer: Tokenizer,
    qwen_config: QwenConfig,
    search_hits: list[SearchHit],
) -> None:
    qwen_tokenizer.enable_truncation(max_length=5)
    qwen_tokenizer.enable_padding(length=10)
    context = ContextBuilder(qwen_tokenizer, qwen_config)
    assert context.build("Вопрос", search_hits).token_count > 10
    assert qwen_tokenizer.truncation is not None
    assert qwen_tokenizer.padding is not None


def test_wrong_tokenizer_and_impossible_instruction_budget(
    tokenizer: Tokenizer,
    qwen_tokenizer: Tokenizer,
) -> None:
    with pytest.raises(ValueError, match="ChatML"):
        ContextBuilder(tokenizer)
    with pytest.raises(ContextBudgetError, match="instructions"):
        ContextBuilder(qwen_tokenizer, QwenConfig(context_window=10, max_answer_tokens=5))


def test_empty_source_rejected(context: ContextBuilder) -> None:
    with pytest.raises(ValueError, match="contains no text"):
        context.build("q", [SearchHit("empty", Chunk("empty.md", " ", 0, 0, 1), 1.0)])


def test_instructions_and_headers_are_counted(
    context: ContextBuilder, search_hits: list[SearchHit]
) -> None:
    prompt = context.build("q", search_hits)
    serialized = render_chatml(build_messages("q", prompt.sources))
    assert prompt.token_count == len(
        context.tokenizer.encode(serialized, add_special_tokens=False).ids
    )
    content_only = sum(
        len(context.tokenizer.encode(message.content).ids) for message in prompt.messages
    )
    assert prompt.token_count > content_only


@pytest.mark.parametrize(
    "create_config",
    [
        lambda: QwenConfig(base_url="localhost:11434/v1"),
        lambda: QwenConfig(base_url="http://localhost:11434"),
        lambda: QwenConfig(model=" "),
        lambda: QwenConfig(tokenizer_name=""),
        lambda: QwenConfig(context_window=0),
        lambda: QwenConfig(max_answer_tokens=0),
        lambda: QwenConfig(max_answer_tokens=8192),
        lambda: QwenConfig(timeout_seconds=0),
        lambda: QwenConfig(timeout_seconds=float("inf")),
        lambda: QwenConfig(temperature=-1.0),
        lambda: QwenConfig(temperature=float("nan")),
    ],
)
def test_invalid_qwen_settings(create_config: Callable[[], QwenConfig]) -> None:
    with pytest.raises(ValueError):
        create_config()
