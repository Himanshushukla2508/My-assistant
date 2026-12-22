"""Things every page needs: page setup, shared services, the Ollama status box.

`st.cache_resource` keeps one copy of the services for the whole app, so the
embedding model and the database are loaded once, not on every click.
"""

from typing import Any

import streamlit as st

from assistant.agent.agent import Assistant
from assistant.agent.services import Services
from assistant.config import get_settings
from assistant.logging_setup import configure_logging


def page_setup(title: str, icon: str) -> None:
    """Must be the first Streamlit call on every page."""
    st.set_page_config(page_title=f"{title} · MyAssistent", page_icon=icon, layout="wide")


@st.cache_resource(show_spinner=False)
def get_services() -> Services:
    """The shared services (model, documents, tasks, emails), created once for the whole app."""
    configure_logging()
    get_settings().ensure_dirs()
    return Services()


@st.cache_resource(show_spinner=False)
def get_assistant() -> Assistant:
    """The shared chat agent, created once for the whole app."""
    return Assistant(services=get_services())


@st.cache_data(ttl=30, show_spinner=False)
def ollama_status() -> dict[str, Any]:
    """Is Ollama running and the model installed? Checked at most every 30 seconds."""
    try:
        return get_services().llm.health()
    except Exception as exc:  # e.g. the ollama package is missing
        return {"ok": False, "message": f"Cannot check Ollama: {exc}", "models": []}


def sidebar_status() -> None:
    """A small box in the sidebar: is the model ready?"""
    status = ollama_status()
    with st.sidebar:
        if status.get("ok"):
            st.success(f"Model ready: {get_settings().chat_model}", icon="✅")
        else:
            st.error(status.get("message", "Ollama is not ready."), icon="⚠️")
            if st.button("Check again", key="check_ollama_again"):
                ollama_status.clear()
                st.rerun()
