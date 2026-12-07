from typing import BinaryIO

import streamlit as st

from hybrid_rag.client.api import ApiClient, ApiError
from hybrid_rag.ingest.registry import LOADERS
from hybrid_rag.logging_config import configure_logging
from hybrid_rag.models import RagAnswer
from hybrid_rag.storage.files import validate_document_name
from hybrid_rag.storage.models import IndexTask

STATUSES = {
    "queued": "Queued",
    "running": "Indexing",
    "succeeded": "Completed",
    "failed": "Failed",
}


def upload_documents(files: list[tuple[str, BinaryIO]], directory: bool = False) -> IndexTask:
    for name, _ in files:
        validate_document_name(name)
    roots = {name.split("/")[0] for name, _ in files}
    if directory and len(roots) == 1 and all("/" in name for name, _ in files):
        files = [(name.split("/", 1)[1], stream) for name, stream in files]
    for _, stream in files:
        stream.seek(0)
    with ApiClient() as client:
        return client.upload(files)


def clear_uploads() -> None:
    # File uploader values are read-only; a new widget key resets the selection.
    st.session_state["upload_generation"] = st.session_state.get("upload_generation", 0) + 1


@st.fragment(run_every="2s")
def show_tasks() -> None:
    page = st.number_input("Task page", min_value=1, value=1, step=1)
    try:
        with ApiClient() as client:
            tasks = client.tasks(limit=20, offset=(page - 1) * 20)
    except ApiError as error:
        st.error(str(error))
        return
    if not tasks:
        st.info("No indexing tasks yet. Upload documents to get started.")
        return
    st.dataframe(
        [
            {
                "ID": task.id,
                "Files": ", ".join(task.files),
                "Status": STATUSES[task.status],
                "Chunks": task.chunk_count,
                "Error": task.error or "",
            }
            for task in tasks
        ],
        hide_index=True,
        width="stretch",
    )


def show_answer(answer: RagAnswer) -> None:
    st.markdown(answer.text)
    if answer.truncated:
        st.warning("The answer reached the output length limit.")
    if answer.citations.invalid:
        st.warning("The model cited unknown sources: " + ", ".join(answer.citations.invalid))
    if not answer.refused and not answer.citations.numbers:
        st.warning("The answer contains no valid source citations.")
    st.caption(f"Corpus version: {answer.corpus_version}")
    for source in answer.sources:
        chunk = source.chunk
        label = f"[{source.number}] {chunk.source}"
        if chunk.page_start is not None:
            label += f" · pp. {chunk.page_start}–{chunk.page_end}"
        with st.expander(label):
            if chunk.heading:
                st.caption(chunk.heading)
            st.text(source.text)
            if source.truncated:
                st.caption("A shortened excerpt was used to generate the answer.")
            if st.button("Show full source", key=f"source-{answer.corpus_version}-{source.number}"):
                try:
                    with ApiClient() as client:
                        full = client.source(source.source_id, answer.corpus_version)
                    st.text(full.chunk.text)
                except ApiError as error:
                    st.error(str(error))


def main() -> None:
    configure_logging()
    st.set_page_config(page_title="hybrid-rag", page_icon="📚", layout="wide")
    st.title("Ask your documents")
    st.caption(
        "Upload documents, wait for indexing, and ask a question. Each question is independent."
    )
    mode = st.radio("Upload", ["Files", "Folder"], horizontal=True, key="upload_mode")
    uploads = st.file_uploader(
        "Documents",
        type=[extension[1:] for extension in LOADERS],
        accept_multiple_files="directory" if mode == "Folder" else True,
        key=f"documents-{st.session_state.get('upload_generation', 0)}",
        help="Choose Folder to include subfolders and preserve document paths.",
    )
    index_column, clear_column = st.columns(2)
    submit_upload = index_column.button("Upload and index", disabled=not uploads)
    clear_column.button(
        "Clear selected files",
        disabled=not uploads,
        on_click=clear_uploads,
        help="Clears this selection. Documents already in the index are kept.",
    )
    if submit_upload:
        try:
            with st.spinner("Uploading documents…"):
                task = upload_documents(
                    [(upload.name, upload) for upload in uploads], directory=mode == "Folder"
                )
            st.success(f"Indexing task created: {task.id}")
            if len(task.files) < len(uploads):
                st.info(
                    f"Skipped {len(uploads) - len(task.files)} auxiliary or empty files "
                    "from Python documentation."
                )
        except (ApiError, ValueError, OSError) as error:
            st.error(str(error))
    st.subheader("Indexing tasks")
    show_tasks()
    question = st.text_area("Your question", key="question")
    submitted = st.button("Ask")
    if submitted:
        st.session_state.pop("answer", None)
        if not question.strip():
            st.error("Enter a non-empty question.")
        else:
            try:
                with st.spinner("Finding an answer…"), ApiClient() as client:
                    st.session_state["answer"] = client.ask(question)
            except ApiError as error:
                st.error(str(error))
    answer = st.session_state.get("answer")
    if isinstance(answer, RagAnswer):
        show_answer(answer)


if __name__ == "__main__":
    main()
