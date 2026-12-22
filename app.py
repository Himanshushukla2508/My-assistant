"""MyAssistent: the chat page (main page).

Start the app from the project folder with:
    streamlit run app.py
The other pages (Documents, Tasks, Emails, System) are in the pages/ folder
and appear in the sidebar automatically.
"""

import streamlit as st

from assistant.errors import AssistantError
from assistant.ui.common import get_assistant, page_setup, sidebar_status

page_setup("Chat", "💬")

assistant = get_assistant()
store = assistant.store

EXAMPLES = [
    "What can you do?",
    "Add a task to submit the project report by Friday 5pm, high priority",
    "Show my pending tasks",
    "Give me my daily summary",
    "What are the main findings in my document?",
]

# --------------------------------------------------------------------------- sidebar

sidebar_status()

with st.sidebar:
    st.header("Conversations")
    if st.button("➕ New chat", key="new_chat"):
        st.session_state.conversation_id = store.create()
        st.rerun()

    conversations = store.list_conversations(limit=30)
    current = st.session_state.get("conversation_id")
    if current is None or not any(c.id == current for c in conversations):
        current = conversations[0].id if conversations else store.create()
        st.session_state.conversation_id = current
        conversations = store.list_conversations(limit=30)

    ids = [c.id for c in conversations]
    titles = {c.id: c.title for c in conversations}
    chosen = st.radio(
        "Recent chats",
        ids,
        index=ids.index(current),
        format_func=lambda cid: titles.get(cid, f"Chat {cid}"),
        label_visibility="collapsed",
    )
    if chosen != current:
        st.session_state.conversation_id = chosen
        st.rerun()

    if st.button("🗑️ Delete this chat", key="delete_chat"):
        store.delete(current)
        st.session_state.pop("conversation_id", None)
        st.rerun()

    st.divider()
    st.header("Add documents")
    upload_key = st.session_state.get("upload_key", 0)
    uploads = st.file_uploader(
        "PDF files", type=["pdf"], accept_multiple_files=True, key=f"chat_upload_{upload_key}"
    )
    if uploads and st.button("Upload and index", key="chat_upload_button"):
        documents = get_assistant().services.documents
        for uploaded in uploads:
            bar = st.progress(0.0, text=f"{uploaded.name}: starting")

            def show(done: int, total: int, message: str, bar=bar, name=uploaded.name) -> None:
                """Move this file's progress bar."""
                bar.progress(min(done / total, 1.0), text=f"{name}: {message}")

            try:
                result = documents.ingest_bytes(uploaded.getvalue(), uploaded.name, progress=show)
                state = store.get_state(current)
                state["last_document_id"] = result.document.id
                store.set_state(current, state)
                if result.already_existed:
                    st.info(f"{uploaded.name} was already uploaded.")
                else:
                    st.success(f"Indexed {uploaded.name} ({result.document.page_count} pages).")
            except AssistantError as exc:
                st.error(f"{uploaded.name}: {exc}")
        st.session_state.upload_key = upload_key + 1  # empties the upload box
        st.caption("Done. You can now ask questions about the document.")

# --------------------------------------------------------------------------- chat

conversation_id = st.session_state.conversation_id
st.title("💬 MyAssistent")
st.caption("Ask about your documents, manage your tasks, or paste an email. Everything runs on your computer.")

messages = store.messages(conversation_id)
if not messages:
    st.markdown("**Try one of these:**")
    columns = st.columns(len(EXAMPLES))
    for column, example in zip(columns, EXAMPLES):
        if column.button(example, key=f"example_{example}"):
            st.session_state.queued_prompt = example
            st.rerun()

for message in messages:
    role = message.role if message.role in ("user", "assistant") else "assistant"
    with st.chat_message(role):
        st.markdown(message.content)
        tools = (message.meta or {}).get("tools") if role == "assistant" else None
        if tools:
            st.caption("🔧 Used: " + ", ".join(tools) + f" · module: {message.meta.get('module', '?')}")

pending = assistant.pending(conversation_id)
if pending:
    with st.container(border=True):
        st.markdown("**Waiting for your confirmation**")
        for line in pending.get("preview", []):
            st.markdown(f"- {line}")
        yes_column, no_column = st.columns(2)
        if yes_column.button("✅ Confirm", type="primary", key="confirm_pending"):
            with st.spinner("Working..."):
                assistant.confirm_pending(conversation_id)
            st.rerun()
        if no_column.button("✖️ Cancel", key="cancel_pending"):
            assistant.cancel_pending(conversation_id)
            st.rerun()

prompt = st.chat_input("Message MyAssistent...")
queued = st.session_state.pop("queued_prompt", None)
if not prompt and queued:
    prompt = queued

if prompt:
    with st.chat_message("user"):
        st.markdown(prompt)
    with st.chat_message("assistant"):
        with st.spinner("Thinking... (a small model on a laptop GPU can take a few seconds)"):
            assistant.handle_message(conversation_id, prompt)
    st.rerun()
