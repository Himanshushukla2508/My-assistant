"""The router: which module does a message belong to?

Small models choose tools badly when they see many at once, so we first pick
ONE module and then show the model only that module's 3-5 tools.

Modes (ASSISTANT_ROUTER_MODE):
- hybrid   (default): clear keywords decide instantly; otherwise ask the model.
- llm:      always ask the model.
- keywords: never ask the model (fastest, least smart).
"""

import logging
import re
from typing import Any, Literal

from pydantic import BaseModel

from assistant import prompts
from assistant.errors import AssistantError

log = logging.getLogger(__name__)

Module = Literal["documents", "tasks", "email", "general"]
MODULES: tuple[str, ...] = ("documents", "tasks", "email", "general")

_KEYWORDS: dict[str, list[str]] = {
    "tasks": [
        r"\btasks?\b", r"\bto-?dos?\b", r"\bremind(?:er|ers)?\b", r"\bdeadlines?\b", r"\bdue\b",
        r"\bpriority\b", r"\bpending\b", r"\boverdue\b", r"\bdaily summary\b", r"\bmy day\b",
        r"\bplan (?:for )?(?:my )?(?:today|day)\b", r"\bmark\b.*\b(?:done|complete)\b",
    ],
    "documents": [
        r"\bpdfs?\b", r"\bdocuments?\b", r"\bdocs?\b", r"\bfiles?\b", r"\bpages?\b", r"\bchapters?\b",
        r"\bkey points?\b", r"\baccording to\b", r"\buploaded\b", r"\bin (?:the|my) (?:book|notes|paper|pdf)\b",
    ],
    "email": [
        r"\be-?mails?\b", r"\bmails?\b", r"\binbox\b", r"\breply\b", r"\brespond\b", r"\bsender\b",
    ],
}
_EMAIL_HEADERS = re.compile(r"^(from|subject)\s*:", re.IGNORECASE | re.MULTILINE)
_SMALL_TALK = re.compile(
    r"^\s*(hi|hello|hey|thanks|thank you|thx|good (morning|afternoon|evening|night)|bye|"
    r"who are you|what can you do|help)\b[\s!.?]*$",
    re.IGNORECASE,
)


class RouteChoice(BaseModel):
    """The model's answer when we ask it to pick a module (structured output)."""

    module: Module


def keyword_scores(message: str) -> dict[str, int]:
    """Count how many keywords of each module appear in the message."""
    lowered = message.lower()
    scores = {module: 0 for module in _KEYWORDS}
    for module, patterns in _KEYWORDS.items():
        for pattern in patterns:
            if re.search(pattern, lowered):
                scores[module] += 1
    if _EMAIL_HEADERS.search(message):
        scores["email"] += 3  # a pasted email with From:/Subject: lines
    return scores


def _history_text(history: list[dict[str, Any]] | None) -> str:
    """The last 4 messages as short plain text, so the model understands follow-ups."""
    if not history:
        return "(none)"
    lines = []
    for message in history[-4:]:
        content = " ".join(str(message.get("content", "")).split())
        lines.append(f"{message.get('role', 'user')}: {content[:200]}")
    return "\n".join(lines)


class Router:
    """Decides which module a message belongs to."""

    def __init__(self, llm: Any, mode: str = "hybrid") -> None:
        """mode: "hybrid", "llm" or "keywords" (see the top of this file)."""
        self.llm = llm
        self.mode = mode

    def route(
        self,
        message: str,
        history: list[dict[str, Any]] | None = None,
        last_module: str | None = None,
    ) -> tuple[str, str]:
        """Return (module, how it was decided): "keywords", "llm" or "fallback"."""
        if _SMALL_TALK.match(message):
            return "general", "keywords"

        # "Confident" = one module has more keyword hits than every other module.
        scores = keyword_scores(message)
        ranked = sorted(scores.items(), key=lambda item: item[1], reverse=True)
        best, best_score = ranked[0]
        second_score = ranked[1][1]
        confident = best_score > 0 and best_score > second_score

        if self.mode == "keywords":
            if confident:
                return best, "keywords"
            return (last_module or "general"), "fallback"

        if self.mode == "hybrid" and confident:
            return best, "keywords"

        try:
            choice = self.llm.structured(
                [
                    {"role": "system", "content": prompts.ROUTER_SYSTEM},
                    {"role": "user", "content": prompts.ROUTER_USER.format(
                        history=_history_text(history), message=message[:1500])},
                ],
                RouteChoice,
            )
            return choice.module, "llm"
        except AssistantError as exc:
            log.warning("Router could not ask the model (%s); using a fallback", exc)
            if confident:
                return best, "keywords"
            return (last_module or "general"), "fallback"
