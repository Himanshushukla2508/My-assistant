"""System page: is everything set up? Settings, Ollama, data counts, recent tool calls, log."""

from dataclasses import asdict

import streamlit as st
from sqlalchemy import func, select

from assistant.config import get_settings
from assistant.db import session_scope
from assistant.models import ChatMessage, Conversation, Document, EmailRecord, Task
from assistant.ui.common import get_assistant, get_services, ollama_status, page_setup, sidebar_status

page_setup("System", "🩺")
sidebar_status()

settings = get_settings()

st.title("🩺 System")

# --------------------------------------------------------------------------- Ollama

st.subheader("Ollama")
status = ollama_status()
if status.get("ok"):
    st.success(status["message"])
else:
    st.error(status.get("message", "Not ready"))
if status.get("models"):
    st.write("Installed models: " + ", ".join(f"`{m}`" for m in status["models"]))
if st.button("Check again"):
    ollama_status.clear()
    st.rerun()

# --------------------------------------------------------------------------- data

st.subheader("Your data")
with session_scope() as session:
    counts = {
        "Documents": session.scalar(select(func.count(Document.id))) or 0,
        "Tasks": session.scalar(select(func.count(Task.id))) or 0,
        "Emails": session.scalar(select(func.count(EmailRecord.id))) or 0,
        "Conversations": session.scalar(select(func.count(Conversation.id))) or 0,
        "Messages": session.scalar(select(func.count(ChatMessage.id))) or 0,
    }
columns = st.columns(len(counts))
for column, (label, value) in zip(columns, counts.items()):
    column.metric(label, value)
st.caption(f"Data folder: {settings.data_dir}")

# --------------------------------------------------------------------------- settings

st.subheader("Settings")
st.caption("Change these in the .env file in the project folder, then restart the app.")
st.json({key: str(value) for key, value in asdict(settings).items()})

# --------------------------------------------------------------------------- tool calls

st.subheader("Recent tool calls")
st.caption("What the agent actually ran. Useful for understanding and debugging it.")
calls = get_assistant().store.recent_tool_calls(limit=30)
if calls:
    st.dataframe(
        [{"time": c["time"], "tool": c["tool"], "ok": c["ok"], "ms": c["ms"], "result": c["result"]} for c in calls]
    )
else:
    st.info("No tool calls yet.")

# --------------------------------------------------------------------------- log

st.subheader("Log (last 60 lines)")
log_file = settings.log_dir / "assistant.log"
if log_file.exists():
    lines = log_file.read_text(encoding="utf-8", errors="replace").splitlines()[-60:]
    st.code("\n".join(lines) or "(empty)", language="text")
else:
    st.info("No log file yet.")

# Keeps the services warm so the next page opens quickly.
get_services()
