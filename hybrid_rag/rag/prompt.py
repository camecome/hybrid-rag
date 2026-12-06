from collections.abc import Sequence
from dataclasses import asdict
from importlib.resources import files

from jinja2 import Environment, PackageLoader, StrictUndefined, TemplateError
from jinja2.sandbox import SandboxedEnvironment

from hybrid_rag.models import ChatMessage, SourceExcerpt

REFUSAL_TEXT = "The documents do not contain this information"

_templates = Environment(
    loader=PackageLoader("hybrid_rag.rag", "templates"),
    undefined=StrictUndefined,
    autoescape=False,
    trim_blocks=True,
    lstrip_blocks=True,
)


def build_messages(query: str, sources: Sequence[SourceExcerpt]) -> tuple[ChatMessage, ...]:
    return (
        ChatMessage("system", _templates.get_template("system.j2").render(refusal=REFUSAL_TEXT)),
        ChatMessage(
            "user", _templates.get_template("user.j2").render(query=query, sources=sources)
        ),
    )


def render_chatml(messages: Sequence[ChatMessage]) -> str:
    """Render one question using qwen.Modelfile ChatML, including the assistant prefix."""
    return (
        "".join(
            f"<|im_start|>{message.role}\n{message.content}<|im_end|>\n" for message in messages
        )
        + "<|im_start|>assistant\n"
    )


def ollama_template() -> str:
    modelfile = files("hybrid_rag.inference").joinpath("qwen.Modelfile").read_text(encoding="utf-8")
    return modelfile.split('"""')[1]


def validate_chat_template(template: str, messages: Sequence[ChatMessage]) -> None:
    if template == ollama_template():
        return
    # Ollama may return the GGUF Jinja template instead of the Go TEMPLATE.
    try:
        rendered = (
            SandboxedEnvironment()
            .from_string(template)
            .render(
                messages=[asdict(message) for message in messages],
                tools=None,
                add_generation_prompt=True,
            )
        )
    except TemplateError as error:
        raise ValueError("Не удалось проверить шаблон сообщений Ollama.") from error
    if rendered != render_chatml(messages):
        raise ValueError("Шаблон Ollama формирует сообщения иначе, чем локальный ChatML.")
