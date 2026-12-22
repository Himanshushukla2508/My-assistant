"""One container for the language model and the three module services.

Everything is created the first time it is used. Tests pass in fakes instead.
"""

from typing import Any

from assistant.documents.service import DocumentService
from assistant.mail.service import EmailService
from assistant.tasks.service import TaskService


class Services:
    """Holds the model and the document, task and email services, so tools can reach them."""

    def __init__(
        self,
        llm: Any = None,
        documents: DocumentService | None = None,
        tasks: TaskService | None = None,
        emails: EmailService | None = None,
    ) -> None:
        """Keep whatever was passed in; the rest is created when first used."""
        self._llm = llm
        self._documents = documents
        self._tasks = tasks
        self._emails = emails

    @property
    def llm(self) -> Any:
        """The language model (Ollama)."""
        if self._llm is None:
            from assistant.llm import get_llm

            self._llm = get_llm()
        return self._llm

    @property
    def documents(self) -> DocumentService:
        """Module 1: documents."""
        if self._documents is None:
            self._documents = DocumentService(llm=self.llm)
        return self._documents

    @property
    def tasks(self) -> TaskService:
        """Module 2: tasks."""
        if self._tasks is None:
            self._tasks = TaskService()
        return self._tasks

    @property
    def emails(self) -> EmailService:
        """Module 3: email."""
        if self._emails is None:
            self._emails = EmailService(llm=self.llm)
        return self._emails
