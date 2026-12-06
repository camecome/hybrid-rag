from pathlib import Path

import pymupdf
import pytest
from tokenizers import Tokenizer, models, pre_tokenizers, processors


@pytest.fixture
def tokenizer() -> Tokenizer:
    vocabulary = ["[UNK]", "[CLS]", "[SEP]", "passage", ":"]
    vocabulary += [f"word{index}" for index in range(1000)]
    result = Tokenizer(
        models.WordLevel({word: index for index, word in enumerate(vocabulary)}, unk_token="[UNK]")
    )
    result.pre_tokenizer = pre_tokenizers.Whitespace()
    result.post_processor = processors.TemplateProcessing(
        single="[CLS] $A [SEP]", special_tokens=[("[CLS]", 1), ("[SEP]", 2)]
    )
    return result


@pytest.fixture
def pdf_path(tmp_path: Path) -> Path:
    path = tmp_path / "guide.pdf"
    with pymupdf.open() as document:
        for index in range(3):
            page = document.new_page()
            page.insert_text((72, 30), "Course notes", fontsize=14, fontname="hebo")
            if index != 1:
                page.insert_text(
                    (72, 100),
                    "First section" if index == 0 else "Second section",
                    fontsize=18,
                    fontname="hebo",
                )
            for row in range(5):
                page.insert_text(
                    (72, 150 + 20 * row),
                    f"Body text on page {index + 1}, line {row}, with useful information.",
                    fontsize=11,
                )
            page.insert_text((72, 810), f"Page {index + 1}", fontsize=9)
        document.save(path)
    return path
