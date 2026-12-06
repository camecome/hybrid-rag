import re
from collections.abc import Sequence

import structlog

from hybrid_rag.models import CitationReport, SourceExcerpt

logger = structlog.get_logger(__name__)


def extract_citations(answer: str, sources: Sequence[SourceExcerpt]) -> CitationReport:
    available = {str(source.number): source.number for source in sources}
    valid: list[int] = []
    invalid: list[str] = []
    for match in re.finditer(r"\[([0-9]+)\]", answer):
        number = available.get(match.group(1))
        if number is None:
            invalid.append(match.group(0))
        else:
            valid.append(number)
    report = CitationReport(
        tuple(dict.fromkeys(valid)), tuple(dict.fromkeys(invalid)), len(valid), len(invalid)
    )
    logger.info(
        "citations_processed", valid_count=report.valid_count, invalid_count=report.invalid_count
    )
    if invalid:
        logger.warning("invalid_citations", references=report.invalid)
    return report
