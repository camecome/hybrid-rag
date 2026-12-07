from hybrid_rag.storage.models import IndexTask

STAGES = {
    "queued": "Queued",
    "indexing": "Reading documents and indexing chunks",
    "building_bm25": "Building BM25 index",
    "publishing": "Publishing index",
    "completed": "Completed",
}


def progress_text(task: IndexTask) -> str:
    progress = task.progress
    stage = "Failed" if task.status == "failed" else STAGES[progress.stage]
    if task.status == "succeeded":
        stage = "Completed"
    parts = [stage]
    if progress.documents_total:
        parts.append(f"documents read: {progress.documents_processed}/{progress.documents_total}")
    parts.append(f"chunks indexed: {progress.chunks_indexed}")
    if progress.current_document:
        parts.append(progress.current_document)
    return " · ".join(parts)
