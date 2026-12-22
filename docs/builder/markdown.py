"""Read the guide's Markdown into simple blocks that the Word and HTML writers share.

It understands the Markdown the guide uses:
    # title (cover page), ## section (starts a new page), ### subsection
    paragraphs, "- " bullet lists, "1. " numbered lists (indent to nest)
    | tables |, ``` code blocks ```, "> " notes
    **bold**, *italic*, `code`, [links](...) and <https://...>
The "**Contents**" list in the Markdown is skipped: each writer makes its own.
"""

import re
from dataclasses import dataclass, field

# --------------------------------------------------------------------------- small helpers


def unescape_md(text: str) -> str:
    """Remove Markdown backslash escapes: "\\*" -> "*"."""
    return re.sub(r"\\([\\`*_{}\[\]()#+\-.!|>])", r"\1", text)


def github_slug(text: str) -> str:
    """The anchor GitHub gives a heading: '5. Project (the code)' -> '5-project-the-code'."""
    plain = re.sub(r"[`*]", "", text).strip().lower()
    plain = re.sub(r"[^\w\- ]", "", plain)
    return plain.replace(" ", "-")


# --------------------------------------------------------------------------- inline text


@dataclass
class Span:
    """A piece of text with one look: bold, italic, code and/or a link."""

    text: str
    bold: bool = False
    italic: bool = False
    code: bool = False
    link: str | None = None  # "#anchor" or "https://..."


# One pattern per kind of inline Markdown, tried left to right.
INLINE = re.compile(
    r"(?P<code>`[^`]+`)"
    r"|\*\*(?P<bold>.+?)\*\*"
    r"|(?<![\w*])\*(?P<italic>[^*\s](?:[^*]*[^*\s])?)\*(?![\w*])"
    r"|\[(?P<link_text>[^\]]+)\]\((?P<link_target>[^)\s]+)\)"
    r"|<(?P<auto>https?://[^>\s]+)>"
)


def parse_inline(text: str, bold: bool = False, italic: bool = False, link: str | None = None) -> list[Span]:
    """Split one line of Markdown into spans: "a **b** `c`" -> [a] [b, bold] [c, code]."""
    spans: list[Span] = []
    pos = 0
    for m in INLINE.finditer(text):
        if m.start() > pos:
            spans.append(Span(unescape_md(text[pos:m.start()]), bold, italic, False, link))
        if m.group("code"):
            spans.append(Span(m.group("code")[1:-1], bold, italic, True, link))
        elif m.group("bold") is not None:
            spans += parse_inline(m.group("bold"), True, italic, link)
        elif m.group("italic") is not None:
            spans += parse_inline(m.group("italic"), bold, True, link)
        elif m.group("link_text") is not None:
            target = m.group("link_target")
            # Links to files of the repository (like README.md) mean nothing in Word or PDF: keep the text only.
            usable = target if target.startswith(("#", "http://", "https://")) else None
            spans += parse_inline(m.group("link_text"), bold, italic, usable)
        else:
            url = m.group("auto")
            spans.append(Span(url, bold, italic, False, url))
        pos = m.end()
    if pos < len(text):
        spans.append(Span(unescape_md(text[pos:]), bold, italic, False, link))
    return [span for span in spans if span.text]


def plain_text(text: str) -> str:
    """The text of a Markdown line without any formatting."""
    return "".join(span.text for span in parse_inline(text))


# --------------------------------------------------------------------------- blocks


@dataclass
class Block:
    """One block of the document."""

    kind: str  # title, cover, toc, heading, para, item, code, table, quote
    text: str = ""
    level: int = 0  # heading level (1 = "##"), list level, or indent level of nested content
    lines: list = field(default_factory=list)  # code lines, or table rows (lists of cells)
    num_id: int = 0  # which list an item belongs to (see Parser.ordered_starts)


HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")
LIST_RE = re.compile(r"^( *)([-*+]|\d+[.)])\s+(.*)$")
BULLETS = 1  # the list number shared by all bullet lists


def indent_level(spaces: int) -> int:
    """How deep an indented line sits: 0-1 spaces = 0, 2-4 = 1, 5 or more = 2."""
    return 0 if spaces < 2 else (1 if spaces < 5 else 2)


def starts_new_block(line: str) -> bool:
    """True if this line ends the paragraph or list item above it."""
    stripped = line.strip()
    return (not stripped
            or stripped.startswith(("```", "|", ">"))
            or stripped in ("---", "***", "___")
            or bool(HEADING_RE.match(stripped) and not line.startswith(" "))
            or bool(LIST_RE.match(line)))


def split_row(line: str) -> list[str]:
    """The cells of one table row: "| a | b |" -> ["a", "b"]."""
    row = line.strip()
    if row.startswith("|"):
        row = row[1:]
    if row.endswith("|") and not row.endswith("\\|"):
        row = row[:-1]
    return [cell.strip() for cell in re.split(r"(?<!\\)\|", row)]


def is_separator(cells: list[str]) -> bool:
    """True for the "|---|---|" line under a table's header."""
    return all(re.fullmatch(r":?-{2,}:?", cell) for cell in cells if cell) and any(cells)


class Parser:
    """Turns Markdown text into a list of Blocks (call parse())."""

    def __init__(self) -> None:
        """Start with no blocks. Everything before the first "##" belongs to the cover page."""
        self.blocks: list[Block] = []
        self.ordered_starts: dict[int, tuple[int, int]] = {}  # numbered list id -> (level, first number)
        self.active: dict[int, int] = {}  # list level -> id of the list open at that level
        self.next_num = 2
        self.cover = True

    def new_ordered(self, level: int, start: int) -> int:
        """Start a new numbered list and return its id."""
        num_id = self.next_num
        self.next_num += 1
        self.ordered_starts[num_id] = (level, start)
        return num_id

    def parse(self, markdown: str) -> list[Block]:
        """Read the whole document, line by line."""
        lines = markdown.splitlines()
        i, n = 0, len(lines)
        while i < n:
            line = lines[i]
            stripped = line.strip()
            spaces = len(line) - len(line.lstrip(" "))

            if not stripped or stripped in ("---", "***", "___"):
                i += 1
                continue

            if stripped.startswith("```"):
                code, i = self._fence(lines, i, spaces)
                self._block(Block("code", level=indent_level(spaces), lines=code), spaces)
                continue

            heading = HEADING_RE.match(stripped) if spaces == 0 else None
            if heading:
                level = len(heading.group(1))
                text = heading.group(2)
                if level == 1 and self.cover:
                    self._block(Block("title", text=text), 0)
                else:
                    if self.cover:  # the first "##" ends the cover; the contents come next
                        self.cover = False
                        self.blocks.append(Block("toc"))
                    self._block(Block("heading", text=text, level=level - 1), 0)
                i += 1
                continue

            if self.cover and stripped == "**Contents**":
                i += 1  # skip the Markdown contents list: each writer builds its own
                while i < n and lines[i].strip() != "---" and not lines[i].startswith("## "):
                    i += 1
                continue

            if stripped.startswith("|"):
                rows = []
                while i < n and lines[i].strip().startswith("|"):
                    cells = split_row(lines[i])
                    if not is_separator(cells):
                        rows.append(cells)
                    i += 1
                self._block(Block("table", level=indent_level(spaces), lines=rows), spaces)
                continue

            if stripped.startswith(">"):
                quoted = []
                while i < n and lines[i].strip().startswith(">"):
                    quoted.append(lines[i].strip()[1:].strip())
                    i += 1
                self._block(Block("quote", text=" ".join(quoted), level=indent_level(spaces)), spaces)
                continue

            item = LIST_RE.match(line)
            if item:
                text_parts = [item.group(3).strip()]
                i += 1
                while i < n and not starts_new_block(lines[i]):
                    text_parts.append(lines[i].strip())
                    i += 1
                self._item(indent_level(len(item.group(1))), item.group(2), " ".join(text_parts))
                continue

            text_parts = [stripped]
            i += 1
            while i < n and not starts_new_block(lines[i]):
                text_parts.append(lines[i].strip())
                i += 1
            kind = "cover" if self.cover else "para"
            self._block(Block(kind, text=" ".join(text_parts), level=indent_level(spaces)), spaces)
        return self.blocks

    @staticmethod
    def _fence(lines: list[str], i: int, spaces: int) -> tuple[list[str], int]:
        """Read a ``` code block; return its lines and the line number after it."""
        code = []
        i += 1
        while i < len(lines) and not lines[i].strip().startswith("```"):
            raw = lines[i].rstrip()
            code.append(raw[spaces:] if raw[:spaces].strip() == "" else raw.lstrip())
            i += 1
        return code, i + 1

    def _block(self, block: Block, spaces: int) -> None:
        """Add a block. An unindented block ends any open list."""
        if spaces < 2:
            self.active.clear()
        self.blocks.append(block)

    def _item(self, level: int, marker: str, text: str) -> None:
        """Add a list item and work out which list it belongs to."""
        for open_level in [lvl for lvl in self.active if lvl > level]:
            del self.active[open_level]
        if marker[0].isdigit():
            current = self.active.get(level)
            if current is None or current == BULLETS:
                current = self.new_ordered(level, int(marker[:-1]))
                self.active[level] = current
            num_id = current
        else:
            self.active[level] = BULLETS
            num_id = BULLETS
        self.blocks.append(Block("item", text=text, level=level, num_id=num_id))


def headings(blocks: list[Block], max_level: int = 2) -> list[tuple[int, str, str]]:
    """(level, text, anchor) of each heading for the contents page. The first heading with a name wins its anchor."""
    seen: set[str] = set()
    result = []
    for block in blocks:
        if block.kind == "heading" and block.level <= max_level:
            slug = github_slug(block.text)
            if slug not in seen:
                seen.add(slug)
                result.append((block.level, block.text, slug))
    return result
