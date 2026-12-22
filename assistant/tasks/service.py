"""Task service: create, list, update and delete tasks, plus the daily summary.

Nothing here uses the language model, so it is fast and easy to test.
The agent's tools and the Tasks page both call these functions.
"""

import difflib
import re
from dataclasses import dataclass, field
from datetime import datetime, time, timedelta

from pydantic import BaseModel, ConfigDict
from sqlalchemy import select

from assistant.config import Settings, get_settings
from assistant.db import now as db_now
from assistant.db import session_scope
from assistant.errors import TaskError
from assistant.models import Task
from assistant.tasks.dates import format_due, is_empty_due, parse_due

PRIORITIES = ("high", "medium", "low")
PRIORITY_ORDER = {"high": 0, "medium": 1, "low": 2}

_PRIORITY_ALIASES = {
    "high": "high", "urgent": "high", "critical": "high", "important": "high", "asap": "high",
    "top": "high", "p1": "high",
    "medium": "medium", "normal": "medium", "med": "medium", "mid": "medium", "moderate": "medium",
    "p2": "medium", "default": "medium",
    "low": "low", "minor": "low", "later": "low", "someday": "low", "p3": "low",
}
_STATUS_ALIASES = {
    "pending": "pending", "open": "pending", "todo": "pending", "to do": "pending", "not done": "pending",
    "undone": "pending", "reopen": "pending", "reopened": "pending", "active": "pending", "incomplete": "pending",
    "done": "done", "complete": "done", "completed": "done", "finished": "done", "closed": "done",
}
_STOP_WORDS = {"the", "task", "todo", "and", "for", "my", "that", "this", "with", "one", "about"}


def normalize_priority(value: object, default: str | None = "medium") -> str | None:
    """Map words like "urgent" or "P1" to low / medium / high."""
    if value is None or str(value).strip() == "":
        return default
    key = str(value).strip().lower().replace(" priority", "")
    if key in _PRIORITY_ALIASES:
        return _PRIORITY_ALIASES[key]
    raise TaskError(f"Unknown priority '{value}'. Use low, medium or high.")


def normalize_status(value: object) -> str:
    """Map words like "completed" or "open" to pending / done."""
    key = str(value).strip().lower()
    if key in _STATUS_ALIASES:
        return _STATUS_ALIASES[key]
    raise TaskError(f"Unknown status '{value}'. Use pending or done.")


class TaskOut(BaseModel):
    """A task as the rest of the app sees it (a plain copy of the database row)."""

    model_config = ConfigDict(from_attributes=True)

    id: int
    title: str
    description: str | None = None
    due_at: datetime | None = None
    priority: str = "medium"
    status: str = "pending"
    source: str = "manual"
    created_at: datetime
    completed_at: datetime | None = None

    def is_overdue(self, now: datetime | None = None) -> bool:
        """True for a pending task whose deadline has passed."""
        return self.status == "pending" and self.due_at is not None and self.due_at < (now or datetime.now())

    def line(self, now: datetime | None = None) -> str:
        """One-line Markdown description, used in chat replies and lists."""
        now = now or datetime.now()
        if self.status == "done":
            mark = "✅"
        elif self.is_overdue(now):
            mark = "⚠️"
        else:
            mark = "⬜"
        due = f"due {format_due(self.due_at, now)}" if self.due_at else "no deadline"
        text = f"{mark} **#{self.id} {self.title}** · {due} · {self.priority} priority"
        if self.is_overdue(now):
            text += " · **overdue**"
        return text


def format_task_list(tasks: list[TaskOut], now: datetime | None = None, empty: str = "No tasks found.") -> str:
    """Tasks as a Markdown bullet list, one line each."""
    if not tasks:
        return empty
    return "\n".join(f"- {t.line(now)}" for t in tasks)


@dataclass
class Resolution:
    """The result of finding a task from the user's words."""

    task: TaskOut | None = None
    candidates: list[TaskOut] = field(default_factory=list)
    message: str = ""


@dataclass
class DailySummary:
    """Today's overview: tasks grouped by deadline, plus a suggested order."""

    now: datetime
    overdue: list[TaskOut]
    due_today: list[TaskOut]
    upcoming: list[TaskOut]
    no_deadline: list[TaskOut]
    done_today: list[TaskOut]
    suggested: list[TaskOut]
    later_count: int = 0  # pending tasks due more than 7 days from now

    @property
    def pending_count(self) -> int:
        """How many tasks are still pending in total."""
        return len(self.overdue) + len(self.due_today) + len(self.upcoming) + len(self.no_deadline) + self.later_count


def _normalize_ref(text: str) -> str:
    """Clean what the user called a task: "the report task" -> "report"."""
    text = text.strip().strip("\"'`").lower()
    text = re.sub(r"^(the|my|a)\s+", "", text)
    text = re.sub(r"\s+(task|todo|to-do|item)$", "", text)
    return " ".join(text.split())


def _which(tasks: list[TaskOut]) -> str:
    """The question to ask when several tasks match."""
    names = ", ".join(f"#{t.id} {t.title}" for t in tasks[:5])
    return f"I found several matching tasks: {names}. Which one do you mean?"


class TaskService:
    """Everything the app can do with tasks (no language model involved)."""

    def __init__(self, settings: Settings | None = None) -> None:
        """Keep the settings (needed for the date order, DMY or MDY)."""
        self.settings = settings or get_settings()

    # ------------------------------------------------------------------ dates

    def parse_due_text(self, due: object, now: datetime | None = None) -> datetime | None:
        """A deadline from words. None = no deadline. Raises if the words make no sense."""
        if isinstance(due, datetime):
            return due.replace(second=0, microsecond=0)
        if is_empty_due(due):
            return None
        parsed = parse_due(str(due), now or datetime.now(), self.settings.date_order)
        if parsed is None:
            raise TaskError(
                f"I couldn't understand the date '{due}'. Try something like 'tomorrow 5pm', "
                "'next Friday' or '2026-12-20'."
            )
        return parsed

    # ------------------------------------------------------------------ create / read

    def create(
        self,
        title: str,
        due: object = None,
        priority: object = None,
        description: str | None = None,
        source: str = "manual",
        now: datetime | None = None,
    ) -> TaskOut:
        """Save a new pending task. The deadline may be words like "tomorrow 5pm"."""
        clean_title = " ".join((title or "").split())
        if not clean_title:
            raise TaskError("A task needs a title.")
        due_at = self.parse_due_text(due, now)
        level = normalize_priority(priority) or "medium"
        with session_scope() as session:
            task = Task(
                title=clean_title[:300],
                description=(description or "").strip() or None,
                due_at=due_at,
                priority=level,
                status="pending",
                source=source,
                created_at=db_now(),
                updated_at=db_now(),
            )
            session.add(task)
            session.flush()
            return TaskOut.model_validate(task)

    def get(self, task_id: int) -> TaskOut:
        """One task by its number, or a clear error if it does not exist."""
        with session_scope() as session:
            task = session.get(Task, int(task_id))
            if task is None:
                raise TaskError(f"There is no task #{task_id}.")
            return TaskOut.model_validate(task)

    def list_tasks(
        self,
        status: str | None = "pending",
        priority: str | None = None,
        due: str | None = "any",
        search: str | None = None,
        now: datetime | None = None,
    ) -> list[TaskOut]:
        """Tasks filtered by status, priority, deadline window and words in the title."""
        now = now or datetime.now()
        status_key = (status or "pending").strip().lower()
        if status_key != "all":
            status_key = normalize_status(status_key)
        priority_key = normalize_priority(priority, default=None) if priority not in (None, "", "any") else None
        due_key = (due or "any").strip().lower().replace(" ", "_")
        words = (search or "").strip().lower()

        with session_scope() as session:
            query = select(Task)
            if status_key != "all":
                query = query.where(Task.status == status_key)
            rows = [TaskOut.model_validate(t) for t in session.scalars(query)]

        week_end = datetime.combine(now.date() + timedelta(days=7), time.max)

        def keep(task: TaskOut) -> bool:
            """True if the task passes every filter."""
            if priority_key and task.priority != priority_key:
                return False
            if words and words not in f"{task.title} {task.description or ''}".lower():
                return False
            if due_key == "today":
                return task.due_at is not None and task.due_at.date() == now.date()
            if due_key == "overdue":
                return task.is_overdue(now)
            if due_key in ("this_week", "week"):
                return task.due_at is not None and task.due_at <= week_end
            if due_key in ("no_date", "none"):
                return task.due_at is None
            return True

        result = [t for t in rows if keep(t)]
        result.sort(key=self._sort_key)
        return result

    @staticmethod
    def _sort_key(task: TaskOut) -> tuple:
        """Sort order: pending first (earliest deadline, then highest priority); done after, newest first."""
        if task.status == "done":
            finished = task.completed_at or task.created_at
            return (1, -finished.timestamp(), 0, task.id)
        due = task.due_at.timestamp() if task.due_at else float("inf")
        return (0, due, PRIORITY_ORDER.get(task.priority, 1), task.id)

    # ------------------------------------------------------------------ update / delete

    def update(
        self,
        task_id: int,
        *,
        title: str | None = None,
        due: object = None,
        priority: object = None,
        status: object = None,
        description: str | None = None,
        now: datetime | None = None,
    ) -> TaskOut:
        """Change only the fields that are given. due="no deadline" removes the deadline."""
        now = now or datetime.now()
        new_priority = normalize_priority(priority, default=None)
        new_status = normalize_status(status) if status not in (None, "") else None
        due_given = due is not None and not (isinstance(due, str) and due.strip() == "")
        new_due = self.parse_due_text(due, now) if due_given else None

        with session_scope() as session:
            task = session.get(Task, int(task_id))
            if task is None:
                raise TaskError(f"There is no task #{task_id}.")
            if title is not None and title.strip():
                task.title = " ".join(title.split())[:300]
            if due_given:
                task.due_at = new_due
            if new_priority:
                task.priority = new_priority
            if new_status and new_status != task.status:
                task.status = new_status
                task.completed_at = now.replace(microsecond=0) if new_status == "done" else None
            if description is not None:
                task.description = description.strip() or None
            task.updated_at = db_now()
            session.flush()
            return TaskOut.model_validate(task)

    def delete(self, task_id: int) -> TaskOut:
        """Delete a task and return a copy of what was deleted."""
        with session_scope() as session:
            task = session.get(Task, int(task_id))
            if task is None:
                raise TaskError(f"There is no task #{task_id}.")
            copy = TaskOut.model_validate(task)
            session.delete(task)
            return copy

    # ------------------------------------------------------------------ finding a task

    def resolve(self, ref: object, include_done: bool = False) -> Resolution:
        """Find the task the user means: "#3", "3", "buy milk", "the report task"..."""
        if ref is None or str(ref).strip() == "":
            return Resolution(message="Which task do you mean? Give its number (like #3) or its title.")
        text = str(ref).strip()

        number = re.fullmatch(r"(?:task\s*)?#?\s*(\d+)", text, flags=re.IGNORECASE)
        if number:
            with session_scope() as session:
                task = session.get(Task, int(number.group(1)))
                if task is None:
                    return Resolution(message=f"There is no task #{number.group(1)}.")
                return Resolution(task=TaskOut.model_validate(task))

        wanted = _normalize_ref(text)
        pool = self.list_tasks(status="all" if include_done else "pending")
        if not pool:
            return Resolution(message="You don't have any tasks yet." if include_done else "You don't have any pending tasks.")

        exact = [t for t in pool if t.title.lower() == wanted]
        if len(exact) == 1:
            return Resolution(task=exact[0])

        partial = [t for t in pool if wanted in t.title.lower() or t.title.lower() in wanted]
        if len(partial) == 1:
            return Resolution(task=partial[0])

        query_words = {w for w in re.findall(r"[a-z0-9]+", wanted) if len(w) > 2 and w not in _STOP_WORDS}
        if query_words:
            scored = [(len(query_words & set(re.findall(r"[a-z0-9]+", t.title.lower()))), t) for t in (partial or pool)]
            scored.sort(key=lambda pair: -pair[0])
            top = scored[0][0] if scored else 0
            best = [t for score, t in scored if score == top and score > 0]
            if len(best) == 1:
                return Resolution(task=best[0])
            if best:
                return Resolution(candidates=best[:5], message=_which(best))

        titles = [t.title.lower() for t in pool]
        close = set(difflib.get_close_matches(wanted, titles, n=3, cutoff=0.6))
        matches = [t for t in pool if t.title.lower() in close]
        if len(matches) == 1:
            return Resolution(task=matches[0])
        if matches or partial:
            candidates = matches or partial
            return Resolution(candidates=candidates[:5], message=_which(candidates))
        kind = "task" if include_done else "pending task"
        return Resolution(message=f"I couldn't find a {kind} matching '{text}'.")

    # ------------------------------------------------------------------ daily summary

    def daily_summary(self, now: datetime | None = None) -> DailySummary:
        """Group pending tasks into overdue / today / next 7 days / no deadline, and suggest an order."""
        now = now or datetime.now()
        pending = self.list_tasks(status="pending", now=now)
        done = self.list_tasks(status="done", now=now)
        horizon = now.date() + timedelta(days=7)

        overdue = [t for t in pending if t.is_overdue(now)]
        due_today = [t for t in pending if t.due_at and t.due_at.date() == now.date() and not t.is_overdue(now)]
        upcoming = [t for t in pending if t.due_at and now.date() < t.due_at.date() <= horizon]
        no_deadline = [t for t in pending if t.due_at is None]
        later = [t for t in pending if t.due_at and t.due_at.date() > horizon]
        done_today = [t for t in done if t.completed_at and t.completed_at.date() == now.date()]

        def by_priority_then_time(task: TaskOut) -> tuple:
            """Sort key: high priority first, then the earliest deadline."""
            return (PRIORITY_ORDER.get(task.priority, 1), task.due_at or datetime.max)

        suggested = (
            sorted(overdue, key=by_priority_then_time)
            + sorted(due_today, key=by_priority_then_time)
            + [t for t in upcoming if t.priority == "high"]
            + [t for t in no_deadline if t.priority == "high"]
        )
        return DailySummary(
            now=now,
            overdue=overdue,
            due_today=due_today,
            upcoming=upcoming,
            no_deadline=no_deadline,
            done_today=done_today,
            suggested=suggested[:6],
            later_count=len(later),
        )

    def format_daily_summary(self, summary: DailySummary) -> str:
        """The daily summary as Markdown, for the chat and the Tasks page."""
        now = summary.now
        lines = [f"### 📅 Daily summary for {now.strftime('%A, %d %B %Y')}"]
        lines.append(
            f"**Pending:** {summary.pending_count} · **Overdue:** {len(summary.overdue)} · "
            f"**Due today:** {len(summary.due_today)} · **Done today:** {len(summary.done_today)}"
        )
        if summary.pending_count == 0:
            lines.append("\nNothing pending. Enjoy your day! 🎉")
            return "\n".join(lines)

        def section(title: str, tasks: list[TaskOut]) -> None:
            """Add a heading and its tasks, but only if there are any."""
            if tasks:
                lines.append(f"\n**{title}**")
                lines.extend(f"- {t.line(now)}" for t in tasks)

        section("⚠️ Overdue", summary.overdue)
        section("Due today", summary.due_today)
        section("Coming up (next 7 days)", summary.upcoming)
        section("No deadline", summary.no_deadline[:5])
        if summary.suggested:
            lines.append("\n**Suggested order**")
            for number, task in enumerate(summary.suggested, start=1):
                reason = "overdue" if task.is_overdue(now) else (
                    "due today" if task.due_at and task.due_at.date() == now.date() else "high priority")
                lines.append(f"{number}. #{task.id} {task.title} ({reason})")
        if summary.done_today:
            lines.append("\n✅ Finished today: " + ", ".join(t.title for t in summary.done_today))
        return "\n".join(lines)
