import json
import re
from collections.abc import Sequence
from functools import cache
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, field_validator

from hybrid_rag.ingest.registry import load_document
from hybrid_rag.models import Chunk, Section


class Evidence(BaseModel):
    model_config = ConfigDict(extra="forbid")
    source: str = Field(min_length=1)
    quote: str = Field(min_length=1)
    url: str = Field(min_length=1)


class Question(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str = Field(min_length=1)
    question: str = Field(min_length=1, max_length=32000)
    answer: str = Field(min_length=1)
    evidence: list[Evidence] = Field(min_length=1)

    @field_validator("id", "question", "answer")
    @classmethod
    def nonblank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Question fields must contain text.")
        return value.strip()


class Dataset(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str
    python_version: str
    archive_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    language: str
    questions: list[Question] = Field(min_length=1)

    @field_validator("questions")
    @classmethod
    def distinct_questions(cls, questions: list[Question]) -> list[Question]:
        if len({item.id for item in questions}) != len(questions):
            raise ValueError("Question IDs must be unique.")
        if len({item.question.casefold() for item in questions}) != len(questions):
            raise ValueError("Questions must be distinct.")
        return questions


class GoldSpan(BaseModel):
    source: str
    section_index: int
    start_char: int
    end_char: int
    quote: str
    url: str


def bind_evidence(dataset: Dataset, documents: Path) -> dict[str, list[GoldSpan]]:
    @cache
    def sections(source: str) -> tuple[Section, ...]:
        if Path(source).name != source or "\\" in source:
            raise ValueError(f"Evidence must use a plain document filename: {source}")
        return tuple(load_document(documents / source))

    result: dict[str, list[GoldSpan]] = {}
    for question in dataset.questions:
        spans: list[GoldSpan] = []
        for evidence in question.evidence:
            if not evidence.quote.strip():
                raise ValueError(f"Empty evidence in {question.id}")
            pattern = re.compile(r"\s+".join(re.escape(word) for word in evidence.quote.split()))
            matches = [
                GoldSpan(
                    source=evidence.source,
                    section_index=index,
                    start_char=match.start(),
                    end_char=match.end(),
                    quote=match[0],
                    url=evidence.url,
                )
                for index, section in enumerate(sections(evidence.source))
                for match in pattern.finditer(section.text)
            ]
            if not matches:
                raise ValueError(f"Evidence for {question.id} is absent from {evidence.source}.")
            spans.extend(matches)
        result[question.id] = spans
    return result


def is_relevant(chunk: Chunk, evidence: Sequence[GoldSpan]) -> bool:
    """Require a complete answer span in one chunk, not merely the right page."""
    return any(
        chunk.source == gold.source
        and chunk.section_index == gold.section_index
        and chunk.start_char <= gold.start_char < gold.end_char <= chunk.end_char
        and " ".join(gold.quote.split()) in " ".join(chunk.text.split())
        for gold in evidence
    )


def write_review(dataset_path: Path, output: Path) -> None:
    dataset = Dataset.model_validate_json(dataset_path.read_bytes())
    lines = [
        f"# {dataset.name}",
        "",
        f"Python {dataset.python_version}; {len(dataset.questions)} questions.",
        "",
        "Draft for human review. Questions and documentation are in English to avoid "
        "confounding lexical retrieval with translation. Answers are for review; "
        "retrieval is scored against the quoted evidence, not generated answers.",
        "",
    ]
    for item in dataset.questions:
        lines += [f"## {item.id}", "", f"**Question:** {item.question}", ""]
        lines += [f"**Answer:** {item.answer}", ""]
        for evidence in item.evidence:
            lines += [
                f"**Source:** [{evidence.source}]({evidence.url})",
                "",
                f"> {' '.join(evidence.quote.split())}",
                "",
            ]
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(lines))


def load_dataset(path: Path) -> Dataset:
    return Dataset.model_validate(json.loads(path.read_text()))
