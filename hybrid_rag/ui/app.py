from typing import BinaryIO

import streamlit as st

from hybrid_rag.client.api import ApiClient, ApiError
from hybrid_rag.ingest.registry import LOADERS
from hybrid_rag.logging_config import configure_logging
from hybrid_rag.models import RagAnswer
from hybrid_rag.storage.models import IndexTask

STATUSES = {
    "queued": "В очереди",
    "running": "Индексация",
    "succeeded": "Готово",
    "failed": "Ошибка",
}


def upload_documents(files: list[tuple[str, BinaryIO]]) -> IndexTask:
    for _, stream in files:
        stream.seek(0)
    with ApiClient() as client:
        return client.upload(files)


@st.fragment(run_every="2s")
def show_tasks() -> None:
    page = st.number_input("Страница задач", min_value=1, value=1, step=1)
    try:
        with ApiClient() as client:
            tasks = client.tasks(limit=20, offset=(page - 1) * 20)
    except ApiError as error:
        st.error(str(error))
        return
    if not tasks:
        st.info("Задач пока нет. Сначала загрузите документы.")
        return
    st.dataframe(
        [
            {
                "ID": task.id,
                "Файлы": ", ".join(task.files),
                "Статус": STATUSES[task.status],
                "Чанки": task.chunk_count,
                "Ошибка": task.error or "",
            }
            for task in tasks
        ],
        hide_index=True,
        width="stretch",
    )


def show_answer(answer: RagAnswer) -> None:
    st.markdown(answer.text)
    if answer.truncated:
        st.warning("Ответ остановлен по лимиту длины.")
    if answer.citations.invalid:
        st.warning("Модель указала неизвестные источники: " + ", ".join(answer.citations.invalid))
    if not answer.refused and not answer.citations.numbers:
        st.warning("В ответе нет корректных ссылок на источники.")
    st.caption(f"Версия корпуса: {answer.corpus_version}")
    for source in answer.sources:
        chunk = source.chunk
        label = f"[{source.number}] {chunk.source}"
        if chunk.page_start is not None:
            label += f" · стр. {chunk.page_start}–{chunk.page_end}"
        with st.expander(label):
            if chunk.heading:
                st.caption(chunk.heading)
            st.text(source.text)
            if source.truncated:
                st.caption("Для ответа использована сокращённая часть фрагмента.")
            if st.button(
                "Показать полный фрагмент", key=f"source-{answer.corpus_version}-{source.number}"
            ):
                try:
                    with ApiClient() as client:
                        full = client.source(source.source_id, answer.corpus_version)
                    st.text(full.chunk.text)
                except ApiError as error:
                    st.error(str(error))


def main() -> None:
    configure_logging()
    st.set_page_config(page_title="hybrid-rag", page_icon="📚", layout="wide")
    st.title("Вопросы к документам")
    st.caption("Загрузите документы, дождитесь индексации и задайте вопрос. Вопросы независимы.")
    uploads = st.file_uploader(
        "Документы", type=[extension[1:] for extension in LOADERS], accept_multiple_files=True
    )
    if st.button("Загрузить и проиндексировать", disabled=not uploads):
        try:
            with st.spinner("Отправляем файлы…"):
                task = upload_documents([(upload.name, upload) for upload in uploads])
            st.success(f"Задача создана: {task.id}")
        except (ApiError, ValueError, OSError) as error:
            st.error(str(error))
    st.subheader("Задачи индексации")
    show_tasks()
    with st.form("question-form"):
        question = st.text_area("Ваш вопрос", key="question")
        submitted = st.form_submit_button("Спросить")
    if submitted:
        st.session_state.pop("answer", None)
        if not question.strip():
            st.error("Введите вопрос, содержащий текст.")
        else:
            try:
                with st.spinner("Ищем ответ…"), ApiClient() as client:
                    st.session_state["answer"] = client.ask(question)
            except ApiError as error:
                st.error(str(error))
    answer = st.session_state.get("answer")
    if isinstance(answer, RagAnswer):
        show_answer(answer)


if __name__ == "__main__":
    main()
