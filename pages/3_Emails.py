"""Emails page: paste or upload an email, see the analysis, draft a reply, make tasks."""

import streamlit as st

from assistant.errors import AssistantError
from assistant.mail.parser import parse_text, parse_upload
from assistant.mail.schemas import CATEGORIES, TONES
from assistant.ui.common import get_services, page_setup, sidebar_status

page_setup("Emails", "✉️")
sidebar_status()

services = get_services()
emails = services.emails
tasks = services.tasks

st.title("✉️ Emails")
st.caption("Nothing is ever sent. Replies are drafts for you to copy into your mail app.")


def show_email(email_id: int, prefix: str) -> None:
    """Analysis, original text, reply drafting and 'make tasks' for one email."""
    try:
        email = emails.get(email_id)
    except AssistantError as exc:
        st.error(str(exc))
        return

    st.markdown(emails.format_analysis(email))
    with st.expander("Original email"):
        st.text(email.as_text())

    if not email.analyzed and st.button("Analyze this email", key=f"{prefix}_analyze_{email.id}"):
        try:
            with st.spinner("Analyzing..."):
                emails.ensure_analyzed(email.id)
            st.rerun()
        except AssistantError as exc:
            st.error(str(exc))

    st.subheader("Reply")
    tone = st.selectbox("Tone", TONES, key=f"{prefix}_tone_{email.id}")
    instructions = st.text_input("What should the reply say? (optional)",
                                 placeholder="accept the meeting and ask for the agenda",
                                 key=f"{prefix}_instructions_{email.id}")
    if st.button("Draft reply", key=f"{prefix}_draft_{email.id}"):
        try:
            with st.spinner("Writing a draft..."):
                emails.draft_reply(email.id, tone=tone, instructions=instructions or None)
            st.rerun()
        except AssistantError as exc:
            st.error(str(exc))
    if email.reply_draft:
        st.caption("Latest draft (use the copy button at the top right of the box):")
        st.code(email.reply_draft, language="text")

    items = emails.action_items_as_tasks(email.id) if email.analyzed else []
    if items:
        st.subheader("Action items → tasks")
        for item in items:
            st.markdown(f"- {item['title']}" + (f" (due: {item['due']})" if item.get("due") else ""))
        # Remember (for this browser session) that the tasks were added, so a second click can't duplicate them.
        added_key = f"tasks_added_from_email_{email.id}"
        if st.session_state.get(added_key):
            st.success(f"Added {st.session_state[added_key]} task(s) from this email. See the Tasks page.")
            return
        sure = st.checkbox("Add these to my task list", key=f"{prefix}_tasks_sure_{email.id}")
        if st.button("Create tasks", disabled=not sure, key=f"{prefix}_tasks_{email.id}"):
            priority = "high" if email.urgency == "urgent" else "medium"
            created = 0
            for item in items:
                try:
                    due = tasks.parse_due_text(item.get("due"))
                except AssistantError:
                    due = None  # vague dates such as "soon" become "no deadline"
                try:
                    tasks.create(item["title"], due=due, priority=priority,
                                 description=f"From email #{email.id}: {email.title()}", source="email")
                    created += 1
                except AssistantError as exc:
                    st.error(f"{item['title']}: {exc}")
            st.session_state[added_key] = created
            st.rerun()


tab_analyze, tab_history = st.tabs(["Analyze an email", "History"])

with tab_analyze:
    uploaded = st.file_uploader("Upload a .eml or .txt file", type=["eml", "txt"], key="email_upload")
    pasted = st.text_area(
        "...or paste the email here",
        height=250,
        placeholder="From: Priya <priya@example.com>\nSubject: Project review on Monday\n\nHi, ...",
    )
    if st.button("Analyze", type="primary", key="email_analyze"):
        try:
            if uploaded is not None:
                parsed = parse_upload(uploaded.name, uploaded.getvalue())
            elif pasted.strip():
                parsed = parse_text(pasted)
            else:
                st.warning("Upload a file or paste an email first.")
                parsed = None
            if parsed is not None:
                with st.spinner("Analyzing the email..."):
                    record = emails.analyze(parsed)
                st.session_state.current_email_id = record.id
        except AssistantError as exc:
            st.error(str(exc))

    if st.session_state.get("current_email_id"):
        st.divider()
        show_email(st.session_state.current_email_id, "current")

with tab_history:
    col_urgent, col_category = st.columns(2)
    urgent_only = col_urgent.checkbox("Only urgent")
    category = col_category.selectbox("Category", ["any", *CATEGORIES])
    saved = emails.list_emails(urgent_only=urgent_only, category=None if category == "any" else category)
    if not saved:
        st.info("No saved emails yet.")
    else:
        labels = {e.id: f"#{e.id} · {e.title()} · {e.urgency if e.analyzed else 'not analyzed'} · {e.category}"
                  for e in saved}
        selected = st.selectbox("Email", list(labels), format_func=lambda eid: labels[eid])
        show_email(selected, "history")
        st.divider()
        sure = st.checkbox("I'm sure", key=f"history_delete_sure_{selected}")
        if st.button("Delete this email", key=f"history_delete_{selected}", disabled=not sure):
            try:
                emails.delete(selected)
                if st.session_state.get("current_email_id") == selected:
                    st.session_state.current_email_id = None
                st.rerun()
            except AssistantError as exc:
                st.error(str(exc))
