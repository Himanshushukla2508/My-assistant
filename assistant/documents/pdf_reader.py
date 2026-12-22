"""Read the text of a PDF, page by page."""

import re
from dataclasses import dataclass
from pathlib import Path

from assistant.errors import DocumentError

_SPACES = re.compile(r"[ \t ]+")
_MANY_NEWLINES = re.compile(r"\n{3,}")
_BROKEN_WORD = re.compile(r"(\w)-\n(?=[a-z])")


@dataclass
class PageText:
    """The text of one PDF page."""

    page_number: int  # starts at 1, like in a PDF viewer
    text: str


def clean_page_text(text: str) -> str:
    """Tidy text taken from a PDF: fix line breaks, extra spaces and split words."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = _BROKEN_WORD.sub(r"\1", text)  # "infor-\nmation" -> "information"
    text = _SPACES.sub(" ", text)
    text = "\n".join(line.strip() for line in text.split("\n"))
    text = _MANY_NEWLINES.sub("\n\n", text)
    return text.strip()


def read_pdf(path: str | Path) -> list[PageText]:
    """Return the text of every page. Pages without text come back empty."""
    from pypdf import PdfReader

    try:
        reader = PdfReader(str(path))
    except Exception as exc:
        raise DocumentError(f"Could not open the PDF ({exc}). The file may be damaged.") from exc

    if reader.is_encrypted:
        try:
            unlocked = reader.decrypt("")
        except Exception as exc:
            raise DocumentError(
                "This PDF is encrypted and could not be opened. Remove the password and upload it again."
            ) from exc
        if not unlocked:
            raise DocumentError("This PDF is password-protected. Remove the password and upload it again.")

    pages: list[PageText] = []
    for number, page in enumerate(reader.pages, start=1):
        try:
            raw = page.extract_text() or ""
        except Exception:
            raw = ""  # one bad page should not stop the whole document
        pages.append(PageText(page_number=number, text=clean_page_text(raw)))
    return pages


def check_has_text(pages: list[PageText], filename: str) -> int:
    """Make sure the PDF has selectable text. Returns the number of characters."""
    if not pages:
        raise DocumentError(f"'{filename}' has no pages.")
    total = sum(len(page.text) for page in pages)
    if total == 0 or total / len(pages) < 20:
        raise DocumentError(
            f"'{filename}' has (almost) no selectable text. It is probably a scanned document. "
            "Scanned PDFs need OCR, which this version does not do."
        )
    return total
