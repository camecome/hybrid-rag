import csv
import json
import sys
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter
from uuid import uuid4

from hybrid_rag.api.schemas import EvaluationIndex
from hybrid_rag.client.api import ApiClient, ApiError
from hybrid_rag.evaluation.archive import pack_documents
from hybrid_rag.evaluation.corpus import CorpusManifest, load_corpus, sha256
from hybrid_rag.evaluation.dataset import bind_evidence, is_relevant, load_dataset
from hybrid_rag.evaluation.provenance import code_version
from hybrid_rag.storage.models import EvaluationOptions

CONFIGURATIONS = (
    EvaluationOptions(chunk_tokens=128, overlap_tokens=16),
    EvaluationOptions(chunk_tokens=256, overlap_tokens=32),
    EvaluationOptions(chunk_tokens=480, overlap_tokens=60),
)
SUMMARY_FIELDS = [
    "chunk_tokens",
    "overlap_tokens",
    "mode",
    "corpus_version",
    "chunk_count",
    "hits",
    "questions",
    "recall_at_5",
]


def validate_index(
    index: EvaluationIndex, options: EvaluationOptions, corpus: CorpusManifest
) -> None:
    if (
        index.chunking != options
        or index.build.chunking.max_tokens != options.chunk_tokens
        or index.build.chunking.overlap_tokens != options.overlap_tokens
    ):
        raise ApiError("The server indexed a different chunk configuration.", "index_mismatch")
    if {item.name: item.sha256 for item in index.documents} != {
        item.name: item.sha256 for item in corpus.documents
    }:
        raise ApiError("The server indexed a different set of documents.", "index_mismatch")
    if index.retrieval.top_k != 5:
        raise ApiError("Recall@5 requires the server to return five hits.", "invalid_config")
    if (
        index.code.source_sha256 != code_version().source_sha256
        or index.build.code.source_sha256 != index.code.source_sha256
        or index.code.dependencies != code_version().dependencies
        or index.build.code.dependencies != index.code.dependencies
    ):
        raise ApiError("CLI and API code differ. Restart both API and worker.", "code_mismatch")


def evaluate(
    client: ApiClient,
    dataset_path: Path,
    corpus_path: Path,
    results_path: Path,
    timeout: float = 7200,
) -> Path:
    """Build three isolated indexes over HTTP and score vector/RRF retrieval on each."""
    if timeout <= 0:
        raise ValueError("The indexing timeout must be positive.")
    dataset = load_dataset(dataset_path)
    corpus = load_corpus(corpus_path)
    if dataset.archive_sha256 != corpus.archive_sha256:
        raise ValueError("The dataset and corpus refer to different documentation archives.")
    if dataset.python_version != corpus.python_version:
        raise ValueError("The dataset and corpus use different Python versions.")
    if any(
        gold.source not in {item.name for item in corpus.documents}
        for question in dataset.questions
        for gold in question.evidence
    ):
        raise ValueError("An evidence document is absent from the corpus manifest.")
    evidence = bind_evidence(dataset, corpus_path / "documents")
    started = datetime.now(UTC)
    run_id = f"{started:%Y%m%dT%H%M%SZ}-{uuid4().hex[:8]}"
    folder = results_path / run_id
    folder.mkdir(parents=True, exist_ok=False)
    experiments: list[dict[str, object]] = []
    manifest: dict[str, object] = {
        "run_id": run_id,
        "status": "running",
        "started_at": started.isoformat(),
        "api_url": client.base_url,
        "dataset": {
            "name": dataset.name,
            "sha256": sha256(dataset_path),
            "questions": len(dataset.questions),
        },
        "corpus": corpus.model_dump(),
        "corpus_manifest_sha256": sha256(corpus_path / "manifest.json"),
        "code": code_version().model_dump(),
        "metric": "Recall@5: fraction of questions with a complete gold span in any top-5 chunk",
        "planned_configurations": [
            {**options.model_dump(), "mode": mode}
            for options in CONFIGURATIONS
            for mode in ("vector", "hybrid")
        ],
        "hybrid": "vector and BM25Plus candidate lists merged by RRF before top-5 selection",
        "experiments": experiments,
    }

    def save_manifest() -> None:
        temporary = folder / "manifest.tmp"
        temporary.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
        temporary.replace(folder / "manifest.json")

    save_manifest()
    sys.stdout.write(f"Dataset: {len(dataset.questions)} questions\n\n")
    sys.stdout.flush()
    try:
        with (
            pack_documents(
                [corpus_path / "documents" / item.name for item in corpus.documents]
            ) as archive,
            (folder / "summary.csv").open("w", newline="") as summary,
            (folder / "details.jsonl").open("w") as details,
        ):
            writer = csv.DictWriter(summary, fieldnames=SUMMARY_FIELDS)
            writer.writeheader()
            summary.flush()
            reference: EvaluationIndex | None = None
            for options in CONFIGURATIONS:
                experiment: dict[str, object] = {**options.model_dump(), "status": "indexing"}
                experiments.append(experiment)
                save_manifest()
                task = client.index_evaluation(archive, options)
                experiment["task_id"] = task.id
                save_manifest()
                task = client.wait(task.id, timeout=timeout)
                if task.corpus_version is None:
                    raise ApiError("The completed task has no corpus version.", "invalid_response")
                index = client.evaluation_index(task.corpus_version)
                experiment["index"] = index.model_dump()
                save_manifest()
                validate_index(index, options, corpus)
                if index.corpus.version != task.corpus_version:
                    raise ApiError("The API returned a different index version.", "index_mismatch")
                if reference is not None and (
                    index.corpus.embedding_model != reference.corpus.embedding_model
                    or index.corpus.dimensions != reference.corpus.dimensions
                    or index.corpus.bm25_config != reference.corpus.bm25_config
                    or index.retrieval != reference.retrieval
                    or index.build.chunking.tokenizer_name
                    != reference.build.chunking.tokenizer_name
                    or index.build.chunking.model_max_tokens
                    != reference.build.chunking.model_max_tokens
                ):
                    raise ApiError("Search settings changed between experiments.", "config_changed")
                reference = index
                for mode in ("vector", "hybrid"):
                    experiment.update(status="searching", mode=mode)
                    save_manifest()
                    hits = 0
                    search_started = perf_counter()
                    for question in dataset.questions:
                        experiment["question_id"] = question.id
                        save_manifest()
                        result = client.search(question.question, mode, task.corpus_version)
                        if result.corpus_version != task.corpus_version or len(result.hits) > 5:
                            raise ApiError(
                                "Invalid search version or hit count.", "invalid_response"
                            )
                        ranks = [
                            rank
                            for rank, hit in enumerate(result.hits, 1)
                            if is_relevant(hit.chunk, evidence[question.id])
                        ]
                        found = bool(ranks)
                        hits += found
                        record = {
                            **options.model_dump(),
                            "mode": mode,
                            "corpus_version": result.corpus_version,
                            "question_id": question.id,
                            "question": question.question,
                            "expected_answer": question.answer,
                            "gold": [gold.model_dump() for gold in evidence[question.id]],
                            "found": found,
                            "first_relevant_rank": ranks[0] if ranks else None,
                            "retrieved": [
                                {
                                    "rank": rank,
                                    **asdict(hit),
                                    "relevant": rank in ranks,
                                    "url": next(
                                        item.url
                                        for item in corpus.documents
                                        if item.name == hit.chunk.source
                                    ),
                                }
                                for rank, hit in enumerate(result.hits, 1)
                            ],
                        }
                        details.write(json.dumps(record, ensure_ascii=False) + "\n")
                        details.flush()
                    total = len(dataset.questions)
                    row = {
                        **options.model_dump(),
                        "mode": mode,
                        "corpus_version": task.corpus_version,
                        "chunk_count": index.corpus.chunk_count,
                        "hits": hits,
                        "questions": total,
                        "recall_at_5": hits / total,
                    }
                    writer.writerow(row)
                    summary.flush()
                    experiment[f"{mode}_seconds"] = round(perf_counter() - search_started, 3)
                    sys.stdout.write(
                        f"chunk={options.chunk_tokens} overlap={options.overlap_tokens} "
                        f"mode={mode:<6}  Recall@5={hits / total:.3f} ({hits}/{total})\n"
                    )
                    sys.stdout.flush()
                experiment.update(status="completed")
                experiment.pop("question_id", None)
                sys.stdout.write("\n")
                save_manifest()
        manifest["status"] = "completed"
    except (Exception, KeyboardInterrupt) as error:
        manifest["status"] = "interrupted" if isinstance(error, KeyboardInterrupt) else "failed"
        manifest["error"] = {
            "type": type(error).__name__,
            "message": str(error),
            "code": error.code if isinstance(error, ApiError) else None,
        }
        sys.stderr.write(f"Evaluation stopped: {error}\nPartial results saved to: {folder}\n")
        raise
    finally:
        manifest["finished_at"] = datetime.now(UTC).isoformat()
        save_manifest()
    return folder
