"""Write the guide's blocks as one printable web page (HTML + CSS).

pdf.py prints this page to PDF with Edge or Chrome. The CSS below decides how
the PDF looks: A4 pages, a footer with "Page 3 of 40", every "##" section on a
new page, and the look of code, tables and notes.

The contents page links to every section. When the page numbers are known
(after a first print, see build_docs.py), they are written next to each entry.
"""

import datetime as dt
from html import escape

from builder.markdown import BULLETS, Block, Parser, github_slug, headings, parse_inline, plain_text

CSS = """
@page {
  size: A4;
  margin: 18mm 17mm 20mm 17mm;
  @bottom-left  { content: "MyAssistent · Project Guide"; font: 8pt "Segoe UI", Arial, sans-serif; color: #5B6475; }
  @bottom-right { content: "Page " counter(page) " of " counter(pages); font: 8pt "Segoe UI", Arial, sans-serif; color: #5B6475; }
}
@page :first {
  @bottom-left  { content: none; }
  @bottom-right { content: none; }
}
html { -webkit-print-color-adjust: exact; print-color-adjust: exact; }
body { font: 10pt/1.45 "Segoe UI", Calibri, Arial, sans-serif; color: #1D2330; margin: 0; }
a { color: #0563C1; text-decoration: none; }
p { margin: 0 0 7pt; }

/* Cover page */
.cover { height: 250mm; display: flex; flex-direction: column; }
.cover h1 { font-size: 34pt; color: #1F3864; margin: 70mm 0 4pt; }
.cover .subtitle { font-size: 20pt; color: #2E5597; border-bottom: 2pt solid #2E5597; padding-bottom: 8pt; margin-bottom: 16pt; }
.cover .note { font-size: 12pt; color: #5B6475; }
.cover .text { font-size: 11.5pt; line-height: 1.55; }
.cover .stamp { margin-top: auto; font-size: 12pt; color: #5B6475; }

/* Contents page */
.toc { break-before: page; }
.toc h2 { border: none; break-before: auto; }
.toc a { display: flex; align-items: baseline; color: #1D2330; }
.toc .t { flex: 0 1 auto; }
.toc .dots { flex: 1 1 auto; border-bottom: 1pt dotted #8A93A3; margin: 0 4pt; min-width: 12pt; }
.toc .pg { flex: 0 0 2.2em; text-align: right; }
.toc .l1 { font-weight: 600; margin-top: 6pt; }
.toc .l2 { font-size: 9pt; margin-left: 14pt; margin-top: 1pt; }

/* Headings: each "##" section starts on a new page */
h2, h3, h4 { break-after: avoid; page-break-after: avoid; }
/* A lead-in line such as "**Module 3: Email**" stays on the same page as the table, code or list after it */
p:has(+ table), p:has(+ pre), p:has(+ .li) { break-after: avoid; }
h2 { break-before: page; font-size: 18pt; color: #1F3864; border-bottom: 1.2pt solid #2E5597;
     padding-bottom: 4pt; margin: 0 0 12pt; }
h3 { font-size: 13pt; color: #2E5597; margin: 16pt 0 6pt; }
h4 { font-size: 11.5pt; color: #2E5597; margin: 12pt 0 4pt; }

/* Lists: one row per item, the marker in its own column */
.li { display: flex; margin: 0 0 3pt; }
.li .mk { flex: 0 0 1.6em; }
.li .lt { flex: 1 1 auto; }

/* Code */
code { font-family: "Cascadia Mono", Consolas, "Courier New", monospace; font-size: 8.6pt;
       background: #EEF0F3; color: #24292F; padding: 0 2pt; border-radius: 2pt; }
pre { font-family: "Cascadia Mono", Consolas, "Courier New", monospace; font-size: 7.6pt; line-height: 1.3;
      background: #F5F7FA; border: 0.75pt solid #D8DEE6; border-radius: 3pt; padding: 6pt 8pt;
      margin: 4pt 0 9pt; white-space: pre-wrap; overflow-wrap: anywhere; break-inside: avoid; }
pre code { background: none; padding: 0; font-size: inherit; }

/* Tables */
table { border-collapse: collapse; width: 100%; margin: 4pt 0 10pt; font-size: 9pt; line-height: 1.35; }
thead { display: table-header-group; }
tr { break-inside: avoid; }
th { background: #E8EEF7; color: #1F3864; text-align: left; }
th, td { border: 0.75pt solid #C5CFDD; padding: 3pt 5pt; vertical-align: top; }
td code, th code { overflow-wrap: break-word; font-size: 8.2pt; }  /* long names may break, short ones never */
td.nw { white-space: nowrap; }  /* short one-word cells such as FR-1.1 or confirm stay on one line */

/* Notes ("> " in the Markdown) */
.notebox { background: #EEF4FB; border-left: 3pt solid #2E5597; padding: 5pt 8pt; margin: 6pt 0 10pt;
           break-inside: avoid; }
"""

BULLET_MARKS = ["•", "–", "▪"]


def roman(number: int) -> str:
    """A small number as lower-case Roman numerals: 4 -> "iv"."""
    values = [(10, "x"), (9, "ix"), (5, "v"), (4, "iv"), (1, "i")]
    out = ""
    for value, letters in values:
        while number >= value:
            out += letters
            number -= value
    return out


def list_marker(level: int, number: int) -> str:
    """The marker of a numbered item, like Word's: level 0 "3.", level 1 "c.", level 2 "iii."."""
    if level == 0:
        return f"{number}."
    if level == 1:
        return f"{chr(ord('a') + (number - 1) % 26)}."
    return f"{roman(number)}."


class HtmlWriter:
    """Turns blocks into one HTML page."""

    def __init__(self, blocks: list[Block], parser: Parser, version: str,
                 page_numbers: dict[str, int] | None = None) -> None:
        """page_numbers: heading anchor -> page, from a first print. Missing means "leave blank"."""
        self.blocks = blocks
        self.parser = parser
        self.version = version
        self.page_numbers = page_numbers or {}
        self.counters: dict[int, int] = {}  # numbered list id -> number of its next item
        self.used_ids: set[str] = set()

    def inline(self, text: str, bold: bool = False) -> str:
        """A line of Markdown as HTML: bold, italic, code and links."""
        out = []
        for span in parse_inline(text, bold=bold):
            piece = escape(span.text)
            if span.code:
                piece = f"<code>{piece}</code>"
            if span.italic:
                piece = f"<em>{piece}</em>"
            if span.bold:
                piece = f"<strong>{piece}</strong>"
            if span.link:
                piece = f'<a href="{escape(span.link)}">{piece}</a>'
            out.append(piece)
        return "".join(out)

    @staticmethod
    def indent(level: int) -> str:
        """A style attribute that moves nested content right, under its list item's text."""
        return f' style="margin-left:{1.6 * level:.1f}em"' if level else ""

    def heading(self, block: Block) -> str:
        """"##" -> <h2>, "###" -> <h3>... The first heading with a name gets it as its id (link target)."""
        tag = f"h{min(block.level, 3) + 1}"
        slug = github_slug(block.text)
        id_attr = ""
        if slug not in self.used_ids:
            self.used_ids.add(slug)
            id_attr = f' id="{escape(slug)}"'
        return f"<{tag}{id_attr}>{self.inline(block.text)}</{tag}>"

    def cover(self, title: Block, texts: list[Block]) -> str:
        """The cover page: title, subtitle, the intro text, and the version and date at the bottom."""
        main, _, sub = plain_text(title.text).partition(":")
        stamp = f"{dt.date.today():%d %B %Y}".lstrip("0")
        stamp = f"Version {self.version} · {stamp}" if self.version else stamp
        parts = [f'<section class="cover"><h1>{escape(main.strip())}</h1>']
        if sub.strip():
            parts.append(f'<div class="subtitle">{escape(sub.strip())}</div>')
        parts.append('<p class="note">Concepts, architecture and workflows, explained in plain language</p>')
        parts += [f'<p class="text">{self.inline(block.text)}</p>' for block in texts]
        parts.append(f'<div class="stamp">{escape(stamp)}</div></section>')
        return "".join(parts)

    def toc(self) -> str:
        """The contents page: one line per section and subsection, with its page number when known."""
        lines = ['<nav class="toc"><h2>Contents</h2>']
        for level, text, slug in headings(self.blocks):
            page = self.page_numbers.get(slug, "")
            lines.append(f'<a class="l{level}" href="#{escape(slug)}"><span class="t">{self.inline(text)}</span>'
                         f'<span class="dots"></span><span class="pg">{page}</span></a>')
        lines.append("</nav>")
        return "".join(lines)

    def item(self, block: Block) -> str:
        """A list item with its bullet or number."""
        if block.num_id == BULLETS:
            marker = BULLET_MARKS[min(block.level, 2)]
        else:
            start = self.parser.ordered_starts[block.num_id][1]
            number = self.counters.get(block.num_id, start)
            self.counters[block.num_id] = number + 1
            marker = list_marker(block.level, number)
        return (f'<div class="li"{self.indent(block.level)}><span class="mk">{marker}</span>'
                f'<div class="lt">{self.inline(block.text)}</div></div>')

    def code(self, block: Block) -> str:
        """A code block, exactly as written."""
        return f"<pre{self.indent(block.level)}><code>{escape(chr(10).join(block.lines))}</code></pre>"

    def cell(self, text: str) -> str:
        """One table cell. A short single word (like "FR-1.1" or "confirm") is never split over two lines."""
        plain = plain_text(text)
        short_word = 0 < len(plain) <= 20 and " " not in plain
        return f'<td class="nw">{self.inline(text)}</td>' if short_word else f"<td>{self.inline(text)}</td>"

    def table(self, block: Block) -> str:
        """A table; its header row repeats if the table continues on the next page."""
        rows = block.lines
        columns = max(len(row) for row in rows)
        rows = [row + [""] * (columns - len(row)) for row in rows]
        head = "".join(f"<th>{self.inline(cell)}</th>" for cell in rows[0])
        body = "".join("<tr>" + "".join(self.cell(cell) for cell in row) + "</tr>" for row in rows[1:])
        style = f' style="margin-left:{1.6 * block.level:.1f}em;width:calc(100% - {1.6 * block.level:.1f}em)"' \
            if block.level else ""
        return f"<table{style}><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"

    def page(self) -> str:
        """The whole HTML page."""
        title = next((b for b in self.blocks if b.kind == "title"), Block("title", text="Project Guide"))
        cover_texts = [b for b in self.blocks if b.kind == "cover"]
        out = [self.cover(title, cover_texts)]
        for block in self.blocks:
            if block.kind == "toc":
                out.append(self.toc())
            elif block.kind == "heading":
                out.append(self.heading(block))
            elif block.kind == "para":
                out.append(f"<p{self.indent(block.level)}>{self.inline(block.text)}</p>")
            elif block.kind == "item":
                out.append(self.item(block))
            elif block.kind == "code":
                out.append(self.code(block))
            elif block.kind == "table":
                out.append(self.table(block))
            elif block.kind == "quote":
                out.append(f'<div class="notebox"{self.indent(block.level)}>{self.inline(block.text)}</div>')
        return (f'<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">'
                f"<title>{escape(plain_text(title.text))}</title><style>{CSS}</style></head>"
                f"<body>{''.join(out)}</body></html>")


def make_html(blocks: list[Block], parser: Parser, version: str, page_numbers: dict[str, int] | None = None) -> str:
    """The guide as one printable HTML page."""
    return HtmlWriter(blocks, parser, version, page_numbers).page()
