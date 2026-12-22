"""Cut document text into small, overlapping pieces ("chunks").

Why: the model can only read a limited amount of text at once, and search works
best on short passages. Each chunk remembers its page so answers can cite it.
The overlap keeps a sentence that falls on a boundary readable in both chunks.
"""

import re
from dataclasses import dataclass

from assistant.documents.pdf_reader import PageText

_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")


@dataclass
class Chunk:
    """A small piece of a document, with the page it came from."""

    text: str
    page_number: int
    index: int  # position of the chunk in the whole document


@dataclass
class Section:
    """A bigger block of text (several pages), used for summaries."""

    text: str
    first_page: int
    last_page: int


def _split_words(text: str, size: int) -> list[str]:
    """Split a too-long sentence at spaces into pieces of at most `size` characters."""
    pieces: list[str] = []
    current = ""
    for word in text.split():
        if len(word) > size:  # an extremely long "word" such as a URL: hard cut
            if current:
                pieces.append(current)
                current = ""
            pieces.extend(word[i : i + size] for i in range(0, len(word), size))
            continue
        candidate = f"{current} {word}" if current else word
        if len(candidate) > size:
            pieces.append(current)
            current = word
        else:
            current = candidate
    if current:
        pieces.append(current)
    return pieces


def _units(text: str, size: int) -> list[str]:
    """Break text into pieces no longer than `size`: paragraphs, then sentences, then words."""
    units: list[str] = []
    for paragraph in re.split(r"\n\s*\n", text):
        paragraph = " ".join(paragraph.split())
        if not paragraph:
            continue
        if len(paragraph) <= size:
            units.append(paragraph)
            continue
        for sentence in _SENTENCE_END.split(paragraph):
            if not sentence:
                continue
            if len(sentence) <= size:
                units.append(sentence)
            else:
                units.extend(_split_words(sentence, size))
    return units


def _overlap_tail(text: str, overlap: int) -> str:
    """The last `overlap` characters of a chunk, starting at a whole word."""
    if overlap <= 0:
        return ""
    tail = text[-overlap:]
    if len(text) > overlap:
        space = tail.find(" ")
        if space != -1:
            tail = tail[space + 1 :]
    return tail.strip()


def split_text(text: str, chunk_size: int = 800, overlap: int = 120) -> list[str]:
    """Split text into chunks of at most `chunk_size` characters with some overlap."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    overlap = max(0, min(overlap, chunk_size // 2))
    chunks: list[str] = []
    current = ""
    for unit in _units(text, chunk_size):
        if not current:
            current = unit
        elif len(current) + 1 + len(unit) <= chunk_size:
            current = f"{current} {unit}"
        else:
            chunks.append(current)
            tail = _overlap_tail(current, overlap)
            if tail and len(tail) + 1 + len(unit) <= chunk_size:
                current = f"{tail} {unit}"
            else:
                current = unit
    if current:
        chunks.append(current)
    return chunks


def chunk_pages(pages: list[PageText], chunk_size: int, overlap: int) -> list[Chunk]:
    """Chunk every page. Chunks never cross pages, so each has exactly one page number."""
    chunks: list[Chunk] = []
    for page in pages:
        for piece in split_text(page.text, chunk_size, overlap):
            chunks.append(Chunk(text=piece, page_number=page.page_number, index=len(chunks)))
    return chunks


def group_into_sections(pages: list[PageText], max_chars: int) -> list[Section]:
    """Join pages into sections of up to `max_chars` characters (for summaries)."""
    sections: list[Section] = []
    parts: list[str] = []
    size = 0
    first_page: int | None = None
    last_page = 0
    for page in pages:
        if not page.text:
            continue
        pieces = split_text(page.text, max_chars, 0) if len(page.text) > max_chars else [" ".join(page.text.split())]
        for piece in pieces:
            if parts and size + 1 + len(piece) > max_chars:
                sections.append(Section(" ".join(parts), first_page or page.page_number, last_page))
                parts, size, first_page = [], 0, None
            if first_page is None:
                first_page = page.page_number
            parts.append(piece)
            size += len(piece) + 1
            last_page = page.page_number
    if parts:
        sections.append(Section(" ".join(parts), first_page or last_page, last_page))
    return sections
