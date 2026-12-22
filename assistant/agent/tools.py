"""The tools the agent can use.

A tool = a name and description (shown to the model), a Pydantic model for its
arguments (checked before anything runs), a Python function that does the
work, and a risk level:

- read:    only looks at data. Runs at once.
- write:   adds data (create a task). Runs at once, but two or more in one
           message count as a bulk action and need confirmation.
- confirm: changes or deletes data. Always asks the user first, showing
           exactly what will happen.

Tool functions return Markdown text, which becomes the assistant's reply
directly. That saves a second trip through the model (important on a slow GPU).
"""

import json
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

from assistant.agent.services import Services
from assistant.documents.service import format_answer
from assistant.errors import EmailError
from assistant.mail.parser import extract_email_from_message, parse_text
from assistant.mail.schemas import Category
from assistant.mail.service import EmailOut
from assistant.tasks.dates import format_due, is_empty_due
from assistant.tasks.service import format_task_list, normalize_priority, normalize_status

Risk = Literal["read", "write", "confirm"]

_BLANK = {"", "null", "none", "n/a", "undefined"}


@dataclass
class ToolContext:
    """What a tool may use while it runs."""

    services: Services
    conversation_id: int | None
    user_message: str
    state: dict[str, Any]  # saved with the conversation (last task, last document, ...)
    now: datetime
    scratch: dict[str, Any] = field(default_factory=dict)  # shared by tools within one message

    def remember(self, **values: Any) -> None:
        """Save small facts in the conversation state, e.g. remember(last_task_id=4)."""
        self.state.update(values)


@dataclass
class Prepared:
    """A risky call checked in advance: either a preview to confirm, or why it can't run."""

    ok: bool
    message: str
    arguments: dict[str, Any] = field(default_factory=dict)


@dataclass
class Tool:
    """One action the model may ask for."""

    name: str
    modules: tuple[str, ...]
    description: str
    args_model: type[BaseModel]
    run: Callable[[Any, ToolContext], str]
    risk: Risk = "read"
    prepare: Callable[[Any, ToolContext], Prepared] | None = None

    def spec(self) -> dict[str, Any]:
        """The description Ollama gives the model (OpenAI-style function schema)."""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": tool_parameters(self.args_model),
            },
        }

    def parse_args(self, raw: dict[str, Any] | None) -> BaseModel:
        """Check the model's arguments. Blank values ("", "null") count as missing."""
        cleaned = {key: value for key, value in (raw or {}).items() if not _is_blank(value)}
        return self.args_model.model_validate(cleaned)


def _is_blank(value: Any) -> bool:
    """True for None and for text that means "nothing" ("", "null", "none"...)."""
    return value is None or (isinstance(value, str) and value.strip().lower() in _BLANK)


def _simplify(prop: dict[str, Any]) -> dict[str, Any]:
    """Make Pydantic's JSON schema easier for a small model: no anyOf-null, no titles."""
    prop = dict(prop)
    if "anyOf" in prop:
        options = [p for p in prop["anyOf"] if p.get("type") != "null"]
        if len(options) == 1:
            merged = dict(options[0])
            if "description" in prop:
                merged["description"] = prop["description"]
            prop = merged
    prop.pop("title", None)
    prop.pop("default", None)
    return prop


def tool_parameters(model: type[BaseModel]) -> dict[str, Any]:
    """The arguments of a tool as a simple JSON schema for the model."""
    schema = model.model_json_schema()
    properties = {name: _simplify(p) for name, p in schema.get("properties", {}).items()}
    return {"type": "object", "properties": properties, "required": list(schema.get("required", []))}


# ---------------------------------------------------------------- argument clean-up helpers

def as_reference(value: Any) -> Any:
    """Models sometimes send 3 instead of "#3"; accept both."""
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return f"#{int(value)}"
    return value


def as_id(value: Any) -> Any:
    """Accept 3, "3" and "#3". Anything else (like "latest") means "not given"."""
    if isinstance(value, str):
        stripped = value.strip().lstrip("#").strip()
        return int(stripped) if stripped.isdigit() else None
    return value


def as_priority(value: Any) -> Any:
    """Turn "urgent", "P1"... into high / medium / low; leave anything else for the check."""
    try:
        return normalize_priority(value, default=None)
    except Exception:
        return value  # the Literal check will report it


def as_status(value: Any) -> Any:
    """Turn "completed", "open"... into done / pending; leave anything else for the check."""
    try:
        return normalize_status(value)
    except Exception:
        return value


# ============================================================================ documents

class NoArgs(BaseModel):
    """For tools that need no arguments."""


class AskDocumentsArgs(BaseModel):
    """Arguments of ask_documents."""

    question: str = Field(description="The user's question, in their own words")
    document: str | None = Field(default=None, description="File name or number of one document, only if the user named one")

    @field_validator("document", mode="before")
    @classmethod
    def clean_document(cls, value: Any) -> Any:
        """Accept a number as well as a name."""
        return as_reference(value)


class DocumentArgs(BaseModel):
    """Arguments of summarize_document and extract_key_points."""

    document: str | None = Field(default=None, description="File name or number of the document, if the user named one")

    @field_validator("document", mode="before")
    @classmethod
    def clean_document(cls, value: Any) -> Any:
        """Accept a number as well as a name."""
        return as_reference(value)


def list_documents(args: NoArgs, ctx: ToolContext) -> str:
    """Tool: list the uploaded PDFs."""
    docs = ctx.services.documents.list_documents()
    if not docs:
        return "You haven't uploaded any documents yet. Use the sidebar or the Documents page to upload a PDF."
    lines = [f"- **#{d.id} {d.filename}** · {d.page_count} pages · uploaded {d.uploaded_at:%d %b %Y}" for d in docs]
    return "Your documents:\n" + "\n".join(lines)


def ask_documents(args: AskDocumentsArgs, ctx: ToolContext) -> str:
    """Tool: answer a question from the documents (RAG), with sources."""
    service = ctx.services.documents
    document_ids = None
    if args.document:
        doc = service.resolve(args.document)
        document_ids = [doc.id]
        ctx.remember(last_document_id=doc.id)
    return format_answer(service.ask(args.question, document_ids=document_ids))


def summarize_document(args: DocumentArgs, ctx: ToolContext) -> str:
    """Tool: summarize one document (the named one, else the last one used)."""
    service = ctx.services.documents
    doc = service.resolve(args.document, fallback_id=ctx.state.get("last_document_id"))
    ctx.remember(last_document_id=doc.id)
    return f"### Summary of {doc.filename}\n\n{service.summarize(doc.id)}"


def extract_key_points(args: DocumentArgs, ctx: ToolContext) -> str:
    """Tool: list the key points of one document."""
    service = ctx.services.documents
    doc = service.resolve(args.document, fallback_id=ctx.state.get("last_document_id"))
    ctx.remember(last_document_id=doc.id)
    points = service.key_points(doc.id)
    return f"### Key points of {doc.filename}\n\n" + "\n".join(f"- {p}" for p in points)


# ============================================================================ tasks

class CreateTaskArgs(BaseModel):
    """Arguments of create_task."""

    title: str = Field(description="Short task title, for example 'Submit project report'")
    due: str | None = Field(default=None, description="Deadline in the user's words, e.g. 'tomorrow 5pm', 'next Friday', '2026-12-20'")
    priority: Literal["low", "medium", "high"] | None = Field(default=None, description="Priority, if the user gave one")
    description: str | None = Field(default=None, description="Extra details, if any")

    @field_validator("priority", mode="before")
    @classmethod
    def clean_priority(cls, value: Any) -> Any:
        """Accept words like "urgent" for high."""
        return as_priority(value)


class ListTasksArgs(BaseModel):
    """Arguments of list_tasks (all optional filters)."""

    status: Literal["pending", "done", "all"] | None = Field(default=None, description="Which tasks to show (default: pending)")
    priority: Literal["low", "medium", "high"] | None = Field(default=None, description="Only this priority")
    due: Literal["today", "overdue", "this_week", "any"] | None = Field(default=None, description="Only tasks due in this window")
    search: str | None = Field(default=None, description="Words to look for in task titles")

    @field_validator("priority", mode="before")
    @classmethod
    def clean_priority(cls, value: Any) -> Any:
        """Accept words like "urgent" for high."""
        return as_priority(value)

    @field_validator("status", "due", mode="before")
    @classmethod
    def lower_case(cls, value: Any) -> Any:
        """"This Week" -> "this_week"."""
        return value.strip().lower().replace(" ", "_") if isinstance(value, str) else value


class UpdateTaskArgs(BaseModel):
    """Arguments of update_task. Only the fields that are given change."""

    task: str = Field(description="Task number like '#3', or the task title")
    title: str | None = Field(default=None, description="New title")
    due: str | None = Field(default=None, description="New deadline in the user's words, or 'no deadline' to remove it")
    priority: Literal["low", "medium", "high"] | None = Field(default=None, description="New priority")
    status: Literal["pending", "done"] | None = Field(default=None, description="'done' marks the task complete, 'pending' reopens it")
    description: str | None = Field(default=None, description="New details")

    @field_validator("task", mode="before")
    @classmethod
    def clean_task(cls, value: Any) -> Any:
        """Accept 3 as well as "#3"."""
        return as_reference(value)

    @field_validator("priority", mode="before")
    @classmethod
    def clean_priority(cls, value: Any) -> Any:
        """Accept words like "urgent" for high."""
        return as_priority(value)

    @field_validator("status", mode="before")
    @classmethod
    def clean_status(cls, value: Any) -> Any:
        """Accept words like "completed" for done."""
        return as_status(value)


class TaskRefArgs(BaseModel):
    """Arguments of delete_task."""

    task: str = Field(description="Task number like '#3', or the task title")

    @field_validator("task", mode="before")
    @classmethod
    def clean_task(cls, value: Any) -> Any:
        """Accept 3 as well as "#3"."""
        return as_reference(value)


def create_task(args: CreateTaskArgs, ctx: ToolContext) -> str:
    """Tool: add one task."""
    task = ctx.services.tasks.create(
        args.title, due=args.due, priority=args.priority, description=args.description, source="chat", now=ctx.now
    )
    ctx.remember(last_task_id=task.id)
    return f"Added: {task.line(ctx.now)}"


def prepare_create_task(args: CreateTaskArgs, ctx: ToolContext) -> Prepared:
    """Preview of create_task, used when several tasks are created at once."""
    due = ctx.services.tasks.parse_due_text(args.due, ctx.now)  # raises a clear error if unreadable
    due_text = f"due {format_due(due, ctx.now)}" if due else "no deadline"
    return Prepared(
        True,
        f"Create task **{args.title}** · {due_text} · {args.priority or 'medium'} priority",
        args.model_dump(mode="json"),
    )


def list_tasks(args: ListTasksArgs, ctx: ToolContext) -> str:
    """Tool: show tasks, filtered."""
    status = args.status or "pending"
    tasks = ctx.services.tasks.list_tasks(
        status=status, priority=args.priority, due=args.due or "any", search=args.search, now=ctx.now
    )
    if not tasks:
        return "No tasks match that."
    heading = "All your tasks:" if status == "all" else f"Your {status} tasks:"
    return heading + "\n" + format_task_list(tasks, ctx.now)


def daily_summary(args: NoArgs, ctx: ToolContext) -> str:
    """Tool: today's overview of tasks."""
    service = ctx.services.tasks
    return service.format_daily_summary(service.daily_summary(ctx.now))


def prepare_update_task(args: UpdateTaskArgs, ctx: ToolContext) -> Prepared:
    """Preview of update_task: which task, and exactly what will change."""
    service = ctx.services.tasks
    found = service.resolve(args.task, include_done=True)
    if found.task is None:
        return Prepared(False, found.message)
    task = found.task
    changes: list[str] = []
    if args.title and args.title.strip() != task.title:
        changes.append(f"rename to **{args.title.strip()}**")
    if args.due is not None:
        if is_empty_due(args.due):
            changes.append("remove the deadline")
        else:
            new_due = service.parse_due_text(args.due, ctx.now)  # raises a clear error if unreadable
            changes.append(f"set the deadline to **{format_due(new_due, ctx.now)}**")
    if args.priority and args.priority != task.priority:
        changes.append(f"set priority to **{args.priority}**")
    if args.status and args.status != task.status:
        changes.append("mark it **done**" if args.status == "done" else "reopen it (pending)")
    if args.description:
        changes.append("update the details")
    if not changes:
        return Prepared(False, f"Task #{task.id} '{task.title}' already looks like that, so there is nothing to change.")
    arguments = args.model_dump(mode="json")
    arguments["task"] = f"#{task.id}"  # pin the exact task so nothing else changes by mistake
    return Prepared(True, f"Update task **#{task.id} {task.title}**: " + ", ".join(changes), arguments)


def update_task(args: UpdateTaskArgs, ctx: ToolContext) -> str:
    """Tool: change a task (runs only after the user confirmed)."""
    service = ctx.services.tasks
    found = service.resolve(args.task, include_done=True)
    if found.task is None:
        return found.message
    task = service.update(
        found.task.id, title=args.title, due=args.due, priority=args.priority,
        status=args.status, description=args.description, now=ctx.now,
    )
    ctx.remember(last_task_id=task.id)
    return f"Updated: {task.line(ctx.now)}"


def prepare_delete_task(args: TaskRefArgs, ctx: ToolContext) -> Prepared:
    """Preview of delete_task: exactly which task will be deleted."""
    found = ctx.services.tasks.resolve(args.task, include_done=True)
    if found.task is None:
        return Prepared(False, found.message)
    task = found.task
    return Prepared(True, f"Delete task **#{task.id} {task.title}** (this cannot be undone)", {"task": f"#{task.id}"})


def delete_task(args: TaskRefArgs, ctx: ToolContext) -> str:
    """Tool: delete a task (runs only after the user confirmed)."""
    service = ctx.services.tasks
    found = service.resolve(args.task, include_done=True)
    if found.task is None:
        return found.message
    deleted = service.delete(found.task.id)
    return f"Deleted task #{deleted.id} **{deleted.title}**."


# ============================================================================ email

class EmailRefArgs(BaseModel):
    """Arguments of analyze_email and create_tasks_from_email."""

    email_id: int | None = Field(default=None, description="Number of a saved email; leave empty for the email in the user's message")

    @field_validator("email_id", mode="before")
    @classmethod
    def clean_id(cls, value: Any) -> Any:
        """Accept 5, "5" and "#5"."""
        return as_id(value)


class DraftReplyArgs(BaseModel):
    """Arguments of draft_reply."""

    email_id: int | None = Field(default=None, description="Number of a saved email; leave empty for the latest one")
    tone: Literal["professional", "friendly", "formal", "short"] | None = Field(default=None, description="Tone of the reply")
    instructions: str | None = Field(default=None, description="What the reply should say, e.g. 'accept and ask for the agenda'")

    @field_validator("email_id", mode="before")
    @classmethod
    def clean_id(cls, value: Any) -> Any:
        """Accept 5, "5" and "#5"."""
        return as_id(value)

    @field_validator("tone", mode="before")
    @classmethod
    def clean_tone(cls, value: Any) -> Any:
        """"Friendly" -> "friendly"."""
        return value.strip().lower() if isinstance(value, str) else value


class ListEmailsArgs(BaseModel):
    """Arguments of list_emails (all optional filters)."""

    urgent_only: bool | None = Field(default=None, description="Only urgent emails")
    category: Category | None = Field(default=None, description="Only this category")

    @field_validator("category", mode="before")
    @classmethod
    def clean_category(cls, value: Any) -> Any:
        """"Work" -> "work"."""
        return value.strip().lower() if isinstance(value, str) else value


def _resolve_email(email_id: int | None, ctx: ToolContext, analyze: bool) -> EmailOut:
    """Find the email the user means: pasted in this message, a number, or the last one used."""
    service = ctx.services.emails
    if "email_id" in ctx.scratch:  # already found by another tool for this same message
        found_id = int(ctx.scratch["email_id"])
        return service.ensure_analyzed(found_id, ctx.now) if analyze else service.get(found_id)

    pasted = extract_email_from_message(ctx.user_message)
    if pasted:
        parsed = parse_text(pasted)
        email = service.analyze(parsed, now=ctx.now) if analyze else service.save_raw(parsed)
    elif email_id is not None:
        email = service.ensure_analyzed(email_id, ctx.now) if analyze else service.get(email_id)
    elif ctx.state.get("last_email_id"):
        last_id = int(ctx.state["last_email_id"])
        email = service.ensure_analyzed(last_id, ctx.now) if analyze else service.get(last_id)
    else:
        raise EmailError(
            "Please paste the full email in your message (with its From/Subject lines if you have them), "
            "or upload it on the Emails page."
        )
    ctx.scratch["email_id"] = email.id
    ctx.remember(last_email_id=email.id)
    return email


def analyze_email(args: EmailRefArgs, ctx: ToolContext) -> str:
    """Tool: summary, urgency, category, action items and deadlines of an email."""
    email = _resolve_email(args.email_id, ctx, analyze=True)
    return ctx.services.emails.format_analysis(email)


def draft_reply(args: DraftReplyArgs, ctx: ToolContext) -> str:
    """Tool: write a reply draft (never sent)."""
    email = _resolve_email(args.email_id, ctx, analyze=False)
    draft = ctx.services.emails.draft_reply(email.id, tone=args.tone, instructions=args.instructions)
    return (
        f"Here is a draft reply to **{email.title()}**. Check and edit it before sending:\n\n"
        f"```text\n{draft}\n```"
    )


def list_emails(args: ListEmailsArgs, ctx: ToolContext) -> str:
    """Tool: list saved emails."""
    emails = ctx.services.emails.list_emails(urgent_only=bool(args.urgent_only), category=args.category, limit=15)
    if not emails:
        return "No saved emails match that."
    lines = []
    for e in emails:
        urgency = e.urgency if e.analyzed else "not analyzed"
        lines.append(f"- **#{e.id} {e.title()}** · {e.sender or 'unknown sender'} · {urgency} · {e.category}")
    return "Your emails:\n" + "\n".join(lines)


def _safe_due(ctx: ToolContext, text: Any) -> datetime | None:
    """Dates in emails are often vague ("soon"); an unreadable one just means no deadline."""
    try:
        return ctx.services.tasks.parse_due_text(text, ctx.now)
    except Exception:
        return None


def prepare_tasks_from_email(args: EmailRefArgs, ctx: ToolContext) -> Prepared:
    """Preview of create_tasks_from_email: the tasks that would be added."""
    email = _resolve_email(args.email_id, ctx, analyze=True)
    items = ctx.services.emails.action_items_as_tasks(email.id)
    if not items:
        return Prepared(False, f"I didn't find any action items in **{email.title()}**.")
    lines = []
    for item in items:
        due = _safe_due(ctx, item["due"])
        lines.append(f"  - {item['title']} · " + (f"due {format_due(due, ctx.now)}" if due else "no deadline"))
    preview = f"Create {len(items)} task(s) from **{email.title()}**:\n" + "\n".join(lines)
    return Prepared(True, preview, {"email_id": email.id})


def create_tasks_from_email(args: EmailRefArgs, ctx: ToolContext) -> str:
    """Tool: add an email's action items as tasks (runs only after the user confirmed)."""
    email = _resolve_email(args.email_id, ctx, analyze=True)
    priority = "high" if email.urgency == "urgent" else "medium"
    created = []
    for item in ctx.services.emails.action_items_as_tasks(email.id):
        task = ctx.services.tasks.create(
            item["title"],
            due=_safe_due(ctx, item["due"]),
            priority=priority,
            description=f"From email #{email.id}: {email.title()}",
            source="email",
            now=ctx.now,
        )
        created.append(task)
    if not created:
        return "There were no action items to add."
    return f"Added {len(created)} task(s) from **{email.title()}**:\n" + format_task_list(created, ctx.now)


# ============================================================================ registry

def _all_tools() -> list[Tool]:
    """Every tool, with the module(s) it belongs to and its risk level."""
    return [
        # Documents
        Tool("list_documents", ("documents",), "List the PDF documents the user has uploaded.",
             NoArgs, list_documents),
        Tool("ask_documents", ("documents",),
             "Answer a question using the content of the user's uploaded documents, with page references.",
             AskDocumentsArgs, ask_documents),
        Tool("summarize_document", ("documents",), "Summarize one uploaded document.",
             DocumentArgs, summarize_document),
        Tool("extract_key_points", ("documents",), "List the key points of one uploaded document.",
             DocumentArgs, extract_key_points),
        # Tasks
        Tool("create_task", ("tasks",), "Create a new task (to-do or reminder). Call once per task.",
             CreateTaskArgs, create_task, risk="write", prepare=prepare_create_task),
        Tool("list_tasks", ("tasks",), "Show tasks, optionally filtered by status, priority, deadline or words.",
             ListTasksArgs, list_tasks),
        Tool("update_task", ("tasks",),
             "Change a task: title, deadline, priority, details, or status ('done' completes it).",
             UpdateTaskArgs, update_task, risk="confirm", prepare=prepare_update_task),
        Tool("delete_task", ("tasks",), "Delete a task.",
             TaskRefArgs, delete_task, risk="confirm", prepare=prepare_delete_task),
        Tool("daily_summary", ("tasks",), "Today's overview: overdue, due today, coming up, suggested order.",
             NoArgs, daily_summary),
        # Email
        Tool("analyze_email", ("email",),
             "Analyze an email: summary, urgency, category, action items and deadlines.",
             EmailRefArgs, analyze_email),
        Tool("draft_reply", ("email",), "Write a draft reply to an email (it is never sent).",
             DraftReplyArgs, draft_reply),
        Tool("list_emails", ("email",), "List saved emails, optionally only urgent ones or one category.",
             ListEmailsArgs, list_emails),
        Tool("create_tasks_from_email", ("email", "tasks"), "Add the action items of an email to the task list.",
             EmailRefArgs, create_tasks_from_email, risk="confirm", prepare=prepare_tasks_from_email),
    ]


TOOLS: dict[str, Tool] = {tool.name: tool for tool in _all_tools()}


def tools_for_module(module: str) -> list[Tool]:
    """The tools the model may see when a message belongs to this module."""
    return [tool for tool in TOOLS.values() if module in tool.modules]


def describe_arguments(args: BaseModel) -> str:
    """Arguments as short JSON text, for previews and logs."""
    return json.dumps(args.model_dump(mode="json"), ensure_ascii=False)
