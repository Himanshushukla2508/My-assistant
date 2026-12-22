"""Error types used across the project.

Every message is written for the user, so the UI can show it as it is.
"""


class AssistantError(Exception):
    """Base class: something went wrong that the user should be told about."""


class LLMError(AssistantError):
    """The language model (Ollama) could not answer."""


class DocumentError(AssistantError):
    """A problem with a PDF or the document store."""


class TaskError(AssistantError):
    """A problem with a task request (unknown task, unreadable date, ...)."""


class EmailError(AssistantError):
    """A problem with an email request."""
