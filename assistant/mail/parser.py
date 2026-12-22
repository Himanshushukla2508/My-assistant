"""Read emails from .eml files, .txt files or pasted text."""

import html
import re
from dataclasses import dataclass
from email import policy
from email.parser import BytesParser

from assistant.errors import EmailError

_HEADER_LINE = re.compile(r"^(from|to|cc|bcc|subject|date|sent|reply-to)\s*:\s*(.*)$", re.IGNORECASE)
_EMAIL_HINT = re.compile(r"^(from|subject|to|date|sent)\s*:", re.IGNORECASE | re.MULTILINE)
_GREETING = re.compile(r"^(hi|hello|dear|hey|good (morning|afternoon|evening))\b", re.IGNORECASE | re.MULTILINE)


@dataclass
class ParsedEmail:
    """An email split into its parts: subject, sender, date and body text."""

    subject: str = ""
    sender: str = ""
    sent_at: str = ""
    body: str = ""

    def as_text(self) -> str:
        """The email as plain text with its header lines, ready for the model."""
        header = []
        if self.sender:
            header.append(f"From: {self.sender}")
        if self.sent_at:
            header.append(f"Date: {self.sent_at}")
        if self.subject:
            header.append(f"Subject: {self.subject}")
        return ("\n".join(header) + "\n\n" + self.body).strip() if header else self.body.strip()


def html_to_text(markup: str) -> str:
    """Very small HTML-to-text conversion for HTML-only emails."""
    markup = re.sub(r"(?is)<(script|style)\b.*?</\1>", " ", markup)
    markup = re.sub(r"(?i)<br\s*/?>|</p>|</div>|</li>|</tr>|</h\d>", "\n", markup)
    text = html.unescape(re.sub(r"<[^>]+>", " ", markup))
    text = re.sub(r"[ \t ]+", " ", text)
    text = "\n".join(line.strip() for line in text.split("\n"))
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def parse_eml(data: bytes) -> ParsedEmail:
    """Read a .eml file (the standard format most mail apps can save)."""
    try:
        message = BytesParser(policy=policy.default).parsebytes(data)
    except Exception as exc:
        raise EmailError(f"Could not read this .eml file: {exc}") from exc

    body = ""
    try:
        part = message.get_body(preferencelist=("plain", "html"))
        if part is not None:
            content = part.get_content()
            body = html_to_text(content) if part.get_content_type() == "text/html" else content
    except Exception:
        body = ""
    if not body.strip():
        for part in message.walk():
            if part.get_content_maintype() != "text":
                continue
            try:
                content = part.get_content()
            except Exception:
                continue
            body = html_to_text(content) if part.get_content_subtype() == "html" else content
            if body.strip():
                break

    return ParsedEmail(
        subject=str(message.get("subject", "") or "").strip(),
        sender=str(message.get("from", "") or "").strip(),
        sent_at=str(message.get("date", "") or "").strip(),
        body=body.strip(),
    )


def parse_text(text: str) -> ParsedEmail:
    """Read pasted email text. Header lines at the top (From:, Subject:...) are optional."""
    lines = (text or "").replace("\r\n", "\n").split("\n")
    fields: dict[str, str] = {}
    index = 0
    while index < len(lines) and not lines[index].strip():
        index += 1
    while index < len(lines):
        match = _HEADER_LINE.match(lines[index].strip())
        if not match:
            break
        fields.setdefault(match.group(1).lower(), match.group(2).strip())
        index += 1
    body = "\n".join(lines[index:]).strip()
    if not body and not fields:  # no header lines at all: the whole text is the body
        body = (text or "").strip()
    return ParsedEmail(
        subject=fields.get("subject", ""),
        sender=fields.get("from", ""),
        sent_at=fields.get("date") or fields.get("sent", ""),
        body=body,
    )


def _decode(data: bytes) -> str:
    """Bytes of a text file to text, trying the common Windows and web encodings."""
    for encoding in ("utf-8-sig", "cp1252", "latin-1"):
        try:
            return data.decode(encoding)
        except UnicodeDecodeError:
            continue
    return data.decode("utf-8", errors="replace")


def parse_upload(filename: str, data: bytes) -> ParsedEmail:
    """Read an uploaded .eml or .txt file."""
    name = (filename or "").lower()
    if name.endswith(".eml"):
        return parse_eml(data)
    if name.endswith(".txt") or name.endswith(".text"):
        return parse_text(_decode(data))
    raise EmailError("Please upload a .eml or .txt file.")


def extract_email_from_message(message: str, min_chars: int = 80) -> str | None:
    """Find an email pasted inside a chat message. Returns None if there isn't one.

    Handles: messages with "From:/Subject:" lines, and messages like
    "Summarize this email:<newline><the email>".
    """
    text = (message or "").strip()
    if not text:
        return None
    hint = _EMAIL_HINT.search(text)
    if hint:
        return text[hint.start():].strip()
    first, _, rest = text.partition("\n")
    if rest.strip() and len(first) < 200 and len(rest.strip()) >= min_chars:
        return rest.strip()
    if len(text) >= 300 and _GREETING.search(text):
        return text
    return None
