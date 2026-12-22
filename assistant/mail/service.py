"""Email service: analyze emails, draft replies, list them, get action items.

Nothing is ever sent: replies are drafts for the user to copy.
"""

from datetime import datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import select

from assistant import prompts
from assistant.config import Settings, get_settings
from assistant.db import now as db_now
from assistant.db import session_scope
from assistant.errors import EmailError
from assistant.mail.parser import ParsedEmail, parse_text
from assistant.mail.schemas import CATEGORIES, TONES, EmailAnalysis
from assistant.models import EmailRecord

MAX_EMAIL_CHARS = 6000  # longer emails are cut so they fit in the model's context

URGENCY_LABELS = {"urgent": "🔴 Urgent", "normal": "🟡 Normal", "low": "🟢 Low"}


class EmailOut(BaseModel):
    """An email as the rest of the app sees it (a plain copy of the database row)."""

    model_config = ConfigDict(from_attributes=True)

    id: int
    subject: str = ""
    sender: str = ""
    sent_at: str = ""
    body: str = ""
    summary: str = ""
    urgency: str = "normal"
    urgency_reason: str = ""
    category: str = "other"
    action_items: list[dict[str, Any]] = Field(default_factory=list)
    deadlines: list[str] = Field(default_factory=list)
    reply_draft: str | None = None
    created_at: datetime

    @property
    def analyzed(self) -> bool:
        """True once the model has analyzed the email (it then has a summary)."""
        return bool(self.summary)

    def as_text(self) -> str:
        """The email as plain text with its header lines."""
        return ParsedEmail(subject=self.subject, sender=self.sender, sent_at=self.sent_at, body=self.body).as_text()

    def title(self) -> str:
        """The subject, or "(no subject)"."""
        return self.subject or "(no subject)"


def _clip(text: str, limit: int = MAX_EMAIL_CHARS) -> str:
    """Shorten a very long email so it fits in the model's context."""
    return text if len(text) <= limit else text[:limit] + "\n[... email shortened ...]"


class EmailService:
    """Everything the app can do with emails."""

    def __init__(self, llm: Any = None, settings: Settings | None = None) -> None:
        """Keep the parts it needs. The model is created later, when first used."""
        self.settings = settings or get_settings()
        self._llm = llm

    @property
    def llm(self) -> Any:
        """The language model (Ollama)."""
        if self._llm is None:
            from assistant.llm import get_llm

            self._llm = get_llm()
        return self._llm

    # ------------------------------------------------------------------ saving / analysis

    def _find_same(self, parsed: ParsedEmail) -> EmailOut | None:
        """The same email pasted twice is saved once: look for one with the same body."""
        with session_scope() as session:
            row = session.scalar(
                select(EmailRecord).where(EmailRecord.body == parsed.body).order_by(EmailRecord.id.desc()).limit(1)
            )
            return EmailOut.model_validate(row) if row is not None else None

    @staticmethod
    def _check(parsed: ParsedEmail) -> None:
        """Refuse an email without real text."""
        if len(parsed.body.strip()) < 10:
            raise EmailError("That email looks empty. Paste the full text of the email.")

    def save_raw(self, email: ParsedEmail | str) -> EmailOut:
        """Save an email without analyzing it (used when only a reply is needed)."""
        parsed = parse_text(email) if isinstance(email, str) else email
        self._check(parsed)
        existing = self._find_same(parsed)
        if existing is not None:
            return existing
        with session_scope() as session:
            row = EmailRecord(
                subject=parsed.subject[:500],
                sender=parsed.sender[:500],
                sent_at=parsed.sent_at[:200],
                body=parsed.body,
                action_items=[],
                deadlines=[],
                created_at=db_now(),
            )
            session.add(row)
            session.flush()
            return EmailOut.model_validate(row)

    def _run_analysis(self, parsed: ParsedEmail, now: datetime | None) -> EmailAnalysis:
        """Ask the model to fill in the EmailAnalysis shape (structured output)."""
        today = (now or datetime.now()).strftime("%A, %d %B %Y")
        messages = [
            {"role": "system", "content": prompts.EMAIL_ANALYSIS_SYSTEM.format(today=today)},
            {"role": "user", "content": prompts.EMAIL_ANALYSIS_USER.format(email=_clip(parsed.as_text()))},
        ]
        return self.llm.structured(messages, EmailAnalysis)

    @staticmethod
    def _apply(row: EmailRecord, analysis: EmailAnalysis) -> None:
        """Copy the model's analysis into the database row."""
        row.summary = analysis.summary.strip() or "(no summary)"
        row.urgency = analysis.urgency
        row.urgency_reason = analysis.urgency_reason.strip()
        row.category = analysis.category if analysis.category in CATEGORIES else "other"
        row.action_items = [item.model_dump() for item in analysis.action_items if item.task.strip()]
        row.deadlines = [d for d in analysis.deadlines if d and d.strip()]

    def analyze(self, email: ParsedEmail | str, now: datetime | None = None) -> EmailOut:
        """Summary, urgency, category, action items and deadlines, saved to the database."""
        parsed = parse_text(email) if isinstance(email, str) else email
        self._check(parsed)
        existing = self._find_same(parsed)
        if existing is not None and existing.analyzed:
            return existing  # analyzed before: no need to ask the model again
        analysis = self._run_analysis(parsed, now)
        with session_scope() as session:
            row = session.get(EmailRecord, existing.id) if existing is not None else None
            if row is None:
                row = EmailRecord(
                    subject=parsed.subject[:500],
                    sender=parsed.sender[:500],
                    sent_at=parsed.sent_at[:200],
                    body=parsed.body,
                    created_at=db_now(),
                )
                session.add(row)
            self._apply(row, analysis)
            session.flush()
            return EmailOut.model_validate(row)

    def ensure_analyzed(self, email_id: int, now: datetime | None = None) -> EmailOut:
        """A saved email, analyzed first if that has not happened yet."""
        email = self.get(email_id)
        if email.analyzed:
            return email
        parsed = ParsedEmail(subject=email.subject, sender=email.sender, sent_at=email.sent_at, body=email.body)
        analysis = self._run_analysis(parsed, now)
        with session_scope() as session:
            row = session.get(EmailRecord, email.id)
            if row is None:
                raise EmailError(f"There is no email #{email_id}.")
            self._apply(row, analysis)
            session.flush()
            return EmailOut.model_validate(row)

    # ------------------------------------------------------------------ reading

    def get(self, email_id: int) -> EmailOut:
        """One email by its number, or a clear error if it does not exist."""
        with session_scope() as session:
            row = session.get(EmailRecord, int(email_id))
            if row is None:
                raise EmailError(f"There is no email #{email_id}.")
            return EmailOut.model_validate(row)

    def list_emails(self, urgent_only: bool = False, category: str | None = None, limit: int = 50) -> list[EmailOut]:
        """Saved emails, newest first, optionally only urgent ones or one category."""
        with session_scope() as session:
            query = select(EmailRecord).order_by(EmailRecord.id.desc()).limit(limit)
            if urgent_only:
                query = query.where(EmailRecord.urgency == "urgent")
            if category and category != "any":
                query = query.where(EmailRecord.category == category)
            return [EmailOut.model_validate(row) for row in session.scalars(query)]

    def latest(self) -> EmailOut | None:
        """The most recently saved email, if any."""
        emails = self.list_emails(limit=1)
        return emails[0] if emails else None

    def delete(self, email_id: int) -> None:
        """Delete a saved email."""
        with session_scope() as session:
            row = session.get(EmailRecord, int(email_id))
            if row is None:
                raise EmailError(f"There is no email #{email_id}.")
            session.delete(row)

    # ------------------------------------------------------------------ replies / tasks

    def draft_reply(self, email_id: int, tone: str | None = "professional", instructions: str | None = None) -> str:
        """Write a reply draft in the chosen tone and save it with the email. Nothing is sent."""
        email = self.get(email_id)
        tone_key = (tone or "professional").strip().lower()
        if tone_key not in TONES:
            tone_key = "professional"
        signature = self.settings.user_name or "[Your name]"
        messages = [
            {"role": "system", "content": prompts.EMAIL_REPLY_SYSTEM.format(
                tone=prompts.TONE_HINTS[tone_key], signature=signature)},
            {"role": "user", "content": prompts.EMAIL_REPLY_USER.format(
                email=_clip(email.as_text()), instructions=(instructions or "").strip() or "nothing specific")},
        ]
        draft = self.llm.chat(messages, temperature=0.4).content.strip()
        if not draft:
            raise EmailError("The model returned an empty reply. Please try again.")
        with session_scope() as session:
            row = session.get(EmailRecord, email.id)
            if row is not None:
                row.reply_draft = draft
        return draft

    def action_items_as_tasks(self, email_id: int) -> list[dict[str, Any]]:
        """Action items in the shape TaskService.create() expects: title + due."""
        email = self.get(email_id)
        tasks = []
        for item in email.action_items:
            title = str(item.get("task", "")).strip()
            if title:
                tasks.append({"title": title, "due": item.get("deadline")})
        return tasks

    # ------------------------------------------------------------------ display

    @staticmethod
    def format_analysis(email: EmailOut) -> str:
        """The analysis as Markdown, for the chat and the Emails page."""
        lines = [f"### ✉️ {email.title()}"]
        if email.sender:
            lines.append(f"**From:** {email.sender}")
        if email.analyzed:
            label = URGENCY_LABELS.get(email.urgency, email.urgency)
            reason = f" ({email.urgency_reason})" if email.urgency_reason else ""
            lines.append(f"**Urgency:** {label}{reason}")
            lines.append(f"**Category:** {email.category}")
            lines += ["", "**Summary**", email.summary]
            if email.action_items:
                lines += ["", "**Action items**"]
                for item in email.action_items:
                    deadline = item.get("deadline")
                    lines.append(f"- {item.get('task', '')}" + (f" (due: {deadline})" if deadline else ""))
            if email.deadlines:
                lines += ["", "**Dates mentioned:** " + ", ".join(email.deadlines)]
        else:
            lines.append("_Not analyzed yet._")
        lines += ["", f"_Saved as email #{email.id}. You can ask me to draft a reply or to add the action items as tasks._"]
        return "\n".join(lines)
