"""Tasks page: add, filter, complete, edit and delete tasks; daily summary."""

import streamlit as st

from assistant.errors import AssistantError
from assistant.tasks.dates import DEFAULT_DUE_TIME
from assistant.ui.common import get_services, page_setup, sidebar_status

page_setup("Tasks", "✅")
sidebar_status()

tasks = get_services().tasks

st.title("✅ Tasks")
st.caption("You can also manage tasks in the chat: \"remind me to call the bank tomorrow 10am\".")

# --------------------------------------------------------------------------- add

with st.expander("➕ Add a task", expanded=False):
    with st.form("add_task", clear_on_submit=True):
        title = st.text_input("Title")
        due = st.text_input("Due (optional)", placeholder="tomorrow 5pm · next Friday · 2026-12-20 18:00")
        priority = st.selectbox("Priority", ["medium", "high", "low"])
        notes = st.text_area("Notes (optional)")
        if st.form_submit_button("Add task", type="primary"):
            try:
                task = tasks.create(title, due=due or None, priority=priority, description=notes or None)
                st.success(f"Added #{task.id} {task.title}")
            except AssistantError as exc:
                st.error(str(exc))

tab_list, tab_summary = st.tabs(["Task list", "Daily summary"])

# --------------------------------------------------------------------------- list

with tab_list:
    col_status, col_priority, col_due, col_search = st.columns(4)
    status = col_status.selectbox("Status", ["pending", "done", "all"])
    priority = col_priority.selectbox("Priority", ["any", "high", "medium", "low"])
    due_filter = col_due.selectbox("Due", ["any", "today", "overdue", "this_week"])
    search = col_search.text_input("Search")

    items = tasks.list_tasks(
        status=status, priority=None if priority == "any" else priority, due=due_filter, search=search or None
    )
    if not items:
        st.info("No tasks match these filters.")

    for task in items:
        col_done, col_text, col_edit, col_delete = st.columns([0.06, 0.70, 0.12, 0.12])
        is_done = col_done.checkbox("done", value=task.status == "done", key=f"done_{task.id}",
                                    label_visibility="collapsed")
        if is_done != (task.status == "done"):  # the user ticked or unticked the box
            tasks.update(task.id, status="done" if is_done else "pending")
            st.rerun()
        col_text.markdown(task.line())
        if task.description:
            col_text.caption(task.description)

        if col_edit.button("Edit", key=f"edit_{task.id}"):
            st.session_state.editing_task = task.id
            st.rerun()

        if st.session_state.get("confirm_delete_task") == task.id:
            if col_delete.button("Confirm", key=f"delete_yes_{task.id}", type="primary"):
                try:
                    tasks.delete(task.id)
                except AssistantError as exc:
                    st.error(str(exc))
                st.session_state.confirm_delete_task = None
                st.rerun()
        elif col_delete.button("Delete", key=f"delete_{task.id}"):
            st.session_state.confirm_delete_task = task.id
            st.rerun()

        if st.session_state.get("editing_task") == task.id:
            with st.form(f"edit_form_{task.id}"):
                new_title = st.text_input("Title", value=task.title)
                if task.due_at is None:
                    current_due = ""
                elif task.due_at.time() == DEFAULT_DUE_TIME:
                    current_due = task.due_at.strftime("%Y-%m-%d")
                else:
                    current_due = task.due_at.strftime("%Y-%m-%d %H:%M")
                new_due = st.text_input("Due (leave empty for no deadline)", value=current_due)
                levels = ["low", "medium", "high"]
                new_priority = st.selectbox("Priority", levels, index=levels.index(task.priority)
                                            if task.priority in levels else 1)
                new_notes = st.text_area("Notes", value=task.description or "")
                save, cancel = st.columns(2)
                if save.form_submit_button("Save", type="primary"):
                    try:
                        tasks.update(task.id, title=new_title, due=new_due.strip() or "no deadline",
                                     priority=new_priority, description=new_notes)
                        st.session_state.editing_task = None
                        st.rerun()
                    except AssistantError as exc:
                        st.error(str(exc))
                if cancel.form_submit_button("Cancel"):
                    st.session_state.editing_task = None
                    st.rerun()

# --------------------------------------------------------------------------- summary

with tab_summary:
    st.markdown(tasks.format_daily_summary(tasks.daily_summary()))
