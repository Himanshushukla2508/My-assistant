"""Documents page: upload PDFs, see them, summarize, key points, ask, delete."""

import streamlit as st

from assistant.documents.service import format_answer
from assistant.errors import AssistantError
from assistant.ui.common import get_services, page_setup, sidebar_status

page_setup("Documents", "📄")
sidebar_status()

documents = get_services().documents

st.title("📄 Documents")
st.caption("Upload PDFs, then ask questions about them here or in the chat. Answers cite file and page.")

tab_upload, tab_library, tab_ask = st.tabs(["Upload", "Library", "Ask a question"])


def progress_bar(name: str):
    """Show a progress bar and return the function that moves it."""
    bar = st.progress(0.0, text=f"{name}: starting")

    def update(done: int, total: int, message: str) -> None:
        """Move the bar to done/total and show the message."""
        bar.progress(min(done / total, 1.0), text=f"{name}: {message}")

    return update


# --------------------------------------------------------------------------- upload

with tab_upload:
    key = st.session_state.get("doc_upload_key", 0)
    files = st.file_uploader("Choose PDF files", type=["pdf"], accept_multiple_files=True, key=f"doc_upload_{key}")
    st.caption("PDFs need selectable text. Scanned pages (pictures of text) are not supported yet.")
    if files and st.button("Upload and index", type="primary", key="doc_upload_button"):
        for uploaded in files:
            try:
                result = documents.ingest_bytes(uploaded.getvalue(), uploaded.name, progress=progress_bar(uploaded.name))
                if result.already_existed:
                    st.info(f"{uploaded.name} was already uploaded (document #{result.document.id}).")
                else:
                    info = result.document
                    st.success(f"Indexed {info.filename}: {info.page_count} pages, {info.chunk_count} chunks.")
            except AssistantError as exc:
                st.error(f"{uploaded.name}: {exc}")
        st.session_state.doc_upload_key = key + 1

# --------------------------------------------------------------------------- library

with tab_library:
    docs = documents.list_documents()
    if not docs:
        st.info("No documents yet. Upload one in the Upload tab.")
    for doc in docs:
        with st.expander(f"#{doc.id} · {doc.filename} · {doc.page_count} pages · {doc.uploaded_at:%d %b %Y}"):
            col_summary, col_points, col_delete = st.columns(3)

            # A second click makes a fresh summary (force=True); the first one is saved.
            summary_label = "Summarize again" if doc.summary else "Summarize"
            if col_summary.button(summary_label, key=f"summarize_{doc.id}"):
                try:
                    documents.summarize(doc.id, force=bool(doc.summary), progress=progress_bar(doc.filename))
                    st.rerun()
                except AssistantError as exc:
                    st.error(str(exc))

            points_label = "Key points again" if doc.key_points else "Key points"
            if col_points.button(points_label, key=f"points_{doc.id}"):
                try:
                    documents.key_points(doc.id, force=bool(doc.key_points), progress=progress_bar(doc.filename))
                    st.rerun()
                except AssistantError as exc:
                    st.error(str(exc))

            sure = col_delete.checkbox("I'm sure", key=f"delete_sure_{doc.id}")
            if col_delete.button("Delete", key=f"delete_{doc.id}", disabled=not sure):
                try:
                    documents.delete(doc.id)
                    st.rerun()
                except AssistantError as exc:
                    st.error(str(exc))

            if doc.summary:
                st.markdown("**Summary**")
                st.markdown(doc.summary)
            if doc.key_points:
                st.markdown("**Key points**")
                st.markdown("\n".join(f"- {point}" for point in doc.key_points))
            if not doc.summary and not doc.key_points:
                st.caption("Summaries take a while on a small GPU (the model reads the document in sections). "
                           "They are saved, so the second time is instant.")

    if docs:
        st.divider()
        with st.expander("Maintenance"):
            st.write("Changed the embedding model in .env? Re-index so search uses the new model.")
            if st.button("Re-index all documents", key="reindex"):
                try:
                    count = documents.reindex_all(progress=progress_bar("Re-indexing"))
                    st.success(f"Re-indexed {count} document(s).")
                except AssistantError as exc:
                    st.error(str(exc))

# --------------------------------------------------------------------------- ask

with tab_ask:
    docs = documents.list_documents()
    if not docs:
        st.info("Upload a document first.")
    else:
        options = {"All documents": None}
        options.update({f"#{d.id} {d.filename}": d.id for d in docs})
        choice = st.selectbox("Search in", list(options))
        question = st.text_input("Your question", key="doc_question")
        if st.button("Ask", type="primary", key="doc_ask") and question.strip():
            selected = options[choice]
            try:
                with st.spinner("Searching and thinking..."):
                    answer = documents.ask(question, document_ids=[selected] if selected else None)
                st.markdown(format_answer(answer))
                for source in answer.sources:
                    with st.expander(f"[{source.number}] {source.filename}, page {source.page}"):
                        st.write(source.excerpt)
            except AssistantError as exc:
                st.error(str(exc))
