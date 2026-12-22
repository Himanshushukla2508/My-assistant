"""The exact shape of an email analysis.

Ollama's "structured output" forces the model to answer with JSON that fits
this shape, so urgency is always one of three words, category one of seven, etc.
"""

from typing import Literal, get_args

from pydantic import BaseModel, Field

Urgency = Literal["urgent", "normal", "low"]
Category = Literal["work", "meeting", "finance", "personal", "promotion", "support", "other"]
Tone = Literal["professional", "friendly", "formal", "short"]

URGENCIES: tuple[str, ...] = get_args(Urgency)
CATEGORIES: tuple[str, ...] = get_args(Category)
TONES: tuple[str, ...] = get_args(Tone)


class ActionItem(BaseModel):
    """One thing the reader of the email must do, with its deadline if there is one."""

    task: str = Field(description="What the reader must do, starting with a verb")
    deadline: str | None = Field(default=None, description="When it is due, as written in the email, or null")


class EmailAnalysis(BaseModel):
    """Everything the model must fill in when it analyzes an email."""

    summary: str = Field(description="2-3 sentences: what the email is about and what is asked")
    urgency: Urgency
    urgency_reason: str = Field(description="One short sentence explaining the urgency")
    category: Category
    action_items: list[ActionItem] = Field(default_factory=list)
    deadlines: list[str] = Field(default_factory=list, description="Every date or deadline mentioned")
