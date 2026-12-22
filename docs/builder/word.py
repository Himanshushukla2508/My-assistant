"""Write the guide's blocks as a Word file (.docx), using only Python's standard library.

A .docx file is a zip archive of XML files ("WordprocessingML"):
    word/document.xml    the text
    word/styles.xml      how headings, code, tables... look
    word/numbering.xml   bullet and numbered lists
    word/footer1.xml     the page footer ("Page 3 of 40")
    plus a few small files that tie the parts together.

The contents page is a real Word table of contents, already filled in with
clickable entries. Word adds the page numbers when you right-click it and
choose "Update Field".
"""

import datetime as dt
import re
import zipfile
from pathlib import Path
from xml.sax.saxutils import escape

from builder.markdown import Block, Parser, Span, github_slug, headings, parse_inline, plain_text, BULLETS

# Sizes are in twentieths of a point ("dxa"): 1440 = 1 inch. Page: A4, 1-inch margins.
PAGE_W, PAGE_H, MARGIN = 11906, 16838, 1440
TEXT_W = PAGE_W - 2 * MARGIN
INDENT_STEP = 360

NAVY, BLUE, MUTED, BORDER = "1F3864", "2E5597", "5B6475", "C5CFDD"
HEADER_FILL, CODE_FILL, CODE_BORDER, NOTE_FILL = "E8EEF7", "F5F7FA", "D8DEE6", "EEF4FB"

W_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
R_NS = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
REL_NS = "http://schemas.openxmlformats.org/package/2006/relationships"
REL_TYPE = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
XML_HEAD = '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'

_INVALID_XML = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")


def xml_text(text: str) -> str:
    """Text made safe to put inside XML."""
    return escape(_INVALID_XML.sub("", text))


def xml_attr(text: str) -> str:
    """Text made safe to put inside an XML attribute (between quotes)."""
    return escape(_INVALID_XML.sub("", text), {'"': "&quot;"})


class Writer:
    """Turns blocks into the XML of document.xml, numbering.xml and the links file."""

    def __init__(self, blocks: list[Block], parser: Parser, version: str) -> None:
        """Give every heading a bookmark name, so links like [see 6.7](#67-...) can jump to it."""
        self.blocks = blocks
        self.parser = parser
        self.version = version
        self.links: dict[str, str] = {}  # web address -> relationship id
        self.bookmarks: dict[str, str] = {}  # GitHub anchor -> Word bookmark name
        self.bookmark_id = 0
        for block in blocks:
            if block.kind == "heading":
                slug = github_slug(block.text)
                name = "s_" + re.sub(r"\W", "_", slug)[:36]
                while name in self.bookmarks.values():
                    name += "x"
                self.bookmarks.setdefault(slug, name)

    # ---- runs and paragraphs

    @staticmethod
    def run(text: str, rpr: str = "") -> str:
        """A "run": a piece of text with one set of character properties."""
        props = f"<w:rPr>{rpr}</w:rPr>" if rpr else ""
        return f'<w:r>{props}<w:t xml:space="preserve">{xml_text(text)}</w:t></w:r>'

    def span_xml(self, span: Span, extra_rpr: str = "") -> str:
        """One span as a run, wrapped in a hyperlink if it is a link."""
        rpr = ""
        if span.code:
            rpr += '<w:rStyle w:val="InlineCode"/>'
        elif span.link:
            rpr += '<w:rStyle w:val="Hyperlink"/>'
        if span.bold:
            rpr += "<w:b/><w:bCs/>"
        if span.italic:
            rpr += "<w:i/><w:iCs/>"
        rpr += extra_rpr
        run = self.run(span.text, rpr)
        if not span.link:
            return run
        if span.link.startswith("#"):
            name = self.bookmarks.get(span.link[1:])
            return f'<w:hyperlink w:anchor="{name}" w:history="1">{run}</w:hyperlink>' if name else run
        rel_id = self.links.setdefault(span.link, f"rId{100 + len(self.links)}")
        return f'<w:hyperlink r:id="{rel_id}" w:history="1">{run}</w:hyperlink>'

    def inline(self, text: str, extra_rpr: str = "", bold: bool = False) -> str:
        """A line of Markdown as runs."""
        return "".join(self.span_xml(span, extra_rpr) for span in parse_inline(text, bold=bold))

    @staticmethod
    def paragraph(content: str, style: str = "", ppr: str = "") -> str:
        """A paragraph with an optional style and extra paragraph properties."""
        style_xml = f'<w:pStyle w:val="{style}"/>' if style else ""
        props = f"<w:pPr>{style_xml}{ppr}</w:pPr>" if (style_xml or ppr) else ""
        return f"<w:p>{props}{content}</w:p>"

    @staticmethod
    def indent(level: int) -> str:
        """Left indent for content nested inside a list."""
        return f'<w:ind w:left="{INDENT_STEP * level}"/>' if level else ""

    # ---- blocks

    def heading(self, block: Block) -> str:
        """A heading with its bookmark (the target of links and of the contents page)."""
        style = f"Heading{min(block.level, 3)}"
        name = self.bookmarks.get(github_slug(block.text), "")
        self.bookmark_id += 1
        start = f'<w:bookmarkStart w:id="{self.bookmark_id}" w:name="{name}"/>' if name else ""
        end = f'<w:bookmarkEnd w:id="{self.bookmark_id}"/>' if name else ""
        return self.paragraph(start + self.inline(block.text) + end, style)

    def title(self, block: Block) -> str:
        """The cover title. "MyAssistent: Project Guide" becomes a title and a subtitle."""
        main, _, sub = plain_text(block.text).partition(":")
        parts = [self.paragraph(self.run(main.strip()), "Title")]
        if sub.strip():
            parts.append(self.paragraph(self.run(sub.strip()), "Subtitle"))
        parts.append(self.paragraph(
            self.run("Concepts, architecture and workflows, explained in plain language"), "CoverNote"))
        return "".join(parts)

    def cover_end(self) -> str:
        """The version and date at the bottom of the cover."""
        stamp = f"{dt.date.today():%d %B %Y}".lstrip("0")
        text = f"Version {self.version} · {stamp}" if self.version else stamp
        return self.paragraph(self.run(text), "CoverNote", '<w:spacing w:before="1600"/>')

    def toc(self) -> str:
        """A Word table of contents, filled in with clickable entries (page numbers come from Word)."""
        entries = headings(self.blocks)
        out = [self.paragraph(self.run("Contents"), "TOCHeading")]
        begin = ('<w:r><w:fldChar w:fldCharType="begin"/></w:r>'
                 '<w:r><w:instrText xml:space="preserve"> TOC \\o "1-2" \\h \\z \\u </w:instrText></w:r>'
                 '<w:r><w:fldChar w:fldCharType="separate"/></w:r>')
        for index, (level, text, slug) in enumerate(entries):
            link = f'<w:hyperlink w:anchor="{self.bookmarks[slug]}" w:history="1">{self.run(plain_text(text))}</w:hyperlink>'
            out.append(self.paragraph((begin if index == 0 else "") + link, f"TOC{level}"))
        out.append(self.paragraph('<w:r><w:fldChar w:fldCharType="end"/></w:r>'))
        out.append(self.paragraph(
            self.run("In Word, right-click the list above and choose Update Field to add page numbers."), "TOCNote"))
        return "".join(out)

    def item(self, block: Block) -> str:
        """A bullet or numbered list item."""
        numbering = (f'<w:numPr><w:ilvl w:val="{block.level}"/>'
                     f'<w:numId w:val="{block.num_id}"/></w:numPr>')
        return self.paragraph(self.inline(block.text), "ListParagraph", numbering)

    def code(self, block: Block) -> str:
        """A code block: one shaded paragraph per line, kept together on one page if possible."""
        lines = block.lines or [""]
        out = []
        for index, line in enumerate(lines):
            keep = "<w:keepNext/>" if index < len(lines) - 1 else ""
            content = self.run(line) if line else ""
            out.append(self.paragraph(content, "Code", keep + self.indent(block.level)))
        out.append(self.paragraph("", "Spacer"))
        return "".join(out)

    def quote(self, block: Block) -> str:
        """A "> note" as a shaded box with a blue bar on the left."""
        return self.paragraph(self.inline(block.text), "Note", self.indent(block.level))

    def table(self, block: Block) -> str:
        """A table with a shaded header row that repeats on every page."""
        rows = block.lines
        columns = max(len(row) for row in rows)
        rows = [row + [""] * (columns - len(row)) for row in rows]
        indent = INDENT_STEP * block.level
        widths = column_widths(rows, TEXT_W - indent)

        grid = "".join(f'<w:gridCol w:w="{width}"/>' for width in widths)
        indent_xml = f'<w:tblInd w:w="{indent}" w:type="dxa"/>' if indent else ""
        out = [
            "<w:tbl><w:tblPr>"
            '<w:tblStyle w:val="GuideTable"/>'
            f'<w:tblW w:w="{sum(widths)}" w:type="dxa"/>'
            f"{indent_xml}"
            '<w:tblLayout w:type="fixed"/>'
            '<w:tblLook w:val="04A0" w:firstRow="1" w:lastRow="0" w:firstColumn="0" '
            'w:lastColumn="0" w:noHBand="0" w:noVBand="1"/>'
            f"</w:tblPr><w:tblGrid>{grid}</w:tblGrid>"
        ]
        for row_index, row in enumerate(rows):
            header = row_index == 0
            row_props = "<w:cantSplit/>" + ("<w:tblHeader/>" if header else "")
            cells = []
            for width, cell in zip(widths, row):
                fill = f'<w:shd w:val="clear" w:color="auto" w:fill="{HEADER_FILL}"/>' if header else ""
                color = f'<w:color w:val="{NAVY}"/>' if header else ""
                content = self.inline(cell, color, bold=header)
                cells.append(f'<w:tc><w:tcPr><w:tcW w:w="{width}" w:type="dxa"/>{fill}</w:tcPr>'
                             f"{self.paragraph(content, 'TableText')}</w:tc>")
            out.append(f"<w:tr><w:trPr>{row_props}</w:trPr>{''.join(cells)}</w:tr>")
        out.append("</w:tbl>")
        out.append(self.paragraph("", "Spacer"))
        return "".join(out)

    def body(self) -> str:
        """The whole of document.xml."""
        out = []
        for block in self.blocks:
            if block.kind == "title":
                out.append(self.title(block))
            elif block.kind == "cover":
                out.append(self.paragraph(self.inline(block.text), "CoverText"))
            elif block.kind == "toc":
                out.append(self.cover_end())
                out.append(self.toc())
            elif block.kind == "heading":
                out.append(self.heading(block))
            elif block.kind == "para":
                out.append(self.paragraph(self.inline(block.text), "", self.indent(block.level)))
            elif block.kind == "item":
                out.append(self.item(block))
            elif block.kind == "code":
                out.append(self.code(block))
            elif block.kind == "table":
                out.append(self.table(block))
            elif block.kind == "quote":
                out.append(self.quote(block))
        section = (
            "<w:sectPr>"
            '<w:footerReference w:type="default" r:id="rId4"/>'
            f'<w:pgSz w:w="{PAGE_W}" w:h="{PAGE_H}"/>'
            f'<w:pgMar w:top="{MARGIN}" w:right="{MARGIN}" w:bottom="{MARGIN}" w:left="{MARGIN}" '
            'w:header="709" w:footer="709" w:gutter="0"/>'
            "<w:titlePg/>"  # no footer on the cover page
            "</w:sectPr>"
        )
        return (f'{XML_HEAD}<w:document xmlns:w="{W_NS}" xmlns:r="{R_NS}"><w:body>'
                f"{''.join(out)}{section}</w:body></w:document>")

    def numbering(self) -> str:
        """numbering.xml: one bullet list style, one numbered style, and a restart for each numbered list."""
        def level(ilvl: int, fmt: str, text: str, left: int, hanging: int) -> str:
            """One level of a list: its number format and indent."""
            return (f'<w:lvl w:ilvl="{ilvl}"><w:start w:val="1"/><w:numFmt w:val="{fmt}"/>'
                    f'<w:lvlText w:val="{text}"/><w:lvlJc w:val="left"/>'
                    f'<w:pPr><w:ind w:left="{left}" w:hanging="{hanging}"/></w:pPr></w:lvl>')

        bullets = (level(0, "bullet", "•", 360, 240) + level(1, "bullet", "–", 720, 240)
                   + level(2, "bullet", "▪", 1080, 240))
        numbers = (level(0, "decimal", "%1.", 360, 300) + level(1, "lowerLetter", "%2.", 720, 300)
                   + level(2, "lowerRoman", "%3.", 1080, 300))
        nums = [f'<w:num w:numId="{BULLETS}"><w:abstractNumId w:val="0"/></w:num>']
        for num_id, (lvl, start) in self.parser.ordered_starts.items():
            nums.append(f'<w:num w:numId="{num_id}"><w:abstractNumId w:val="1"/>'
                        f'<w:lvlOverride w:ilvl="{lvl}"><w:startOverride w:val="{start}"/>'
                        f"</w:lvlOverride></w:num>")
        return (f'{XML_HEAD}<w:numbering xmlns:w="{W_NS}">'
                f'<w:abstractNum w:abstractNumId="0"><w:multiLevelType w:val="hybridMultilevel"/>{bullets}'
                f'</w:abstractNum><w:abstractNum w:abstractNumId="1">'
                f'<w:multiLevelType w:val="hybridMultilevel"/>{numbers}</w:abstractNum>'
                f"{''.join(nums)}</w:numbering>")

    def document_rels(self) -> str:
        """The list of parts and web links document.xml refers to."""
        rels = [
            f'<Relationship Id="rId1" Type="{REL_TYPE}/styles" Target="styles.xml"/>',
            f'<Relationship Id="rId2" Type="{REL_TYPE}/numbering" Target="numbering.xml"/>',
            f'<Relationship Id="rId3" Type="{REL_TYPE}/settings" Target="settings.xml"/>',
            f'<Relationship Id="rId4" Type="{REL_TYPE}/footer" Target="footer1.xml"/>',
        ]
        for url, rel_id in self.links.items():
            rels.append(f'<Relationship Id="{rel_id}" Type="{REL_TYPE}/hyperlink" '
                        f'Target="{xml_attr(url)}" TargetMode="External"/>')
        return f'{XML_HEAD}<Relationships xmlns="{REL_NS}">{"".join(rels)}</Relationships>'


def column_widths(rows: list[list[str]], total: int) -> list[int]:
    """Share the table width out like Word's auto-fit: long columns get more room,
    but every column stays wide enough for its longest word (up to 22 characters)."""
    columns = len(rows[0])
    per_char = 100  # about one character of 9.5 pt text, plus a little air
    padding = 240
    natural, minimum = [], []
    for c in range(columns):
        texts = [plain_text(row[c]) for row in rows]
        longest_line = max((len(text) for text in texts), default=0)
        longest_word = max((len(word) for text in texts for word in text.split()), default=0)
        natural.append(min(longest_line, 400) * per_char + padding)
        minimum.append(max(min(longest_word, 22) * per_char + padding, 700))
    if sum(natural) <= total:
        widths = [w * total / sum(natural) for w in natural]
    elif sum(minimum) >= total:
        widths = [w * total / sum(minimum) for w in minimum]
    else:
        spare = total - sum(minimum)
        extra = [n - m for n, m in zip(natural, minimum)]
        widths = [m + spare * e / sum(extra) for m, e in zip(minimum, extra)]
    widths = [int(w) for w in widths]
    widths[-1] += total - sum(widths)
    return widths


# --------------------------------------------------------------------------- the fixed parts


def styles_xml() -> str:
    """styles.xml: fonts, sizes, colours and spacing of every kind of paragraph."""
    def para_style(style_id: str, name: str, ppr: str = "", rpr: str = "", based: str = "Normal",
                   next_style: str = "Normal", extra: str = "") -> str:
        """One paragraph style."""
        return (f'<w:style w:type="paragraph" w:styleId="{style_id}"><w:name w:val="{name}"/>'
                f'<w:basedOn w:val="{based}"/><w:next w:val="{next_style}"/>{extra}<w:qFormat/>'
                f"<w:pPr>{ppr}</w:pPr><w:rPr>{rpr}</w:rPr></w:style>")

    def font(name: str) -> str:
        """Use this font for every kind of character."""
        return f'<w:rFonts w:ascii="{name}" w:hAnsi="{name}" w:eastAsia="{name}" w:cs="{name}"/>'

    code_borders = "".join(
        f'<w:{side} w:val="single" w:sz="4" w:space="4" w:color="{CODE_BORDER}"/>'
        for side in ("top", "left", "bottom", "right"))
    table_borders = "".join(
        f'<w:{side} w:val="single" w:sz="4" w:space="0" w:color="{BORDER}"/>'
        for side in ("top", "left", "bottom", "right", "insideH", "insideV"))
    right_tab = f'<w:tabs><w:tab w:val="right" w:leader="dot" w:pos="{TEXT_W}"/></w:tabs>'

    styles = [
        '<w:docDefaults><w:rPrDefault><w:rPr>' + font("Calibri")
        + '<w:sz w:val="21"/><w:szCs w:val="21"/><w:lang w:val="en-GB"/></w:rPr></w:rPrDefault>'
        '<w:pPrDefault><w:pPr><w:spacing w:after="120" w:line="276" w:lineRule="auto"/>'
        "</w:pPr></w:pPrDefault></w:docDefaults>",
        '<w:style w:type="paragraph" w:default="1" w:styleId="Normal"><w:name w:val="Normal"/>'
        '<w:qFormat/><w:rPr><w:color w:val="1D2330"/></w:rPr></w:style>',
        '<w:style w:type="character" w:default="1" w:styleId="DefaultParagraphFont">'
        '<w:name w:val="Default Paragraph Font"/><w:uiPriority w:val="1"/><w:semiHidden/>'
        "<w:unhideWhenUsed/></w:style>",
        '<w:style w:type="table" w:default="1" w:styleId="TableNormal"><w:name w:val="Normal Table"/>'
        '<w:uiPriority w:val="99"/><w:semiHidden/><w:unhideWhenUsed/><w:tblPr>'
        '<w:tblInd w:w="0" w:type="dxa"/><w:tblCellMar><w:top w:w="0" w:type="dxa"/>'
        '<w:left w:w="108" w:type="dxa"/><w:bottom w:w="0" w:type="dxa"/>'
        '<w:right w:w="108" w:type="dxa"/></w:tblCellMar></w:tblPr></w:style>',
        para_style("Title", "Title",
                   '<w:spacing w:before="3200" w:after="120"/>',
                   f'<w:b/><w:bCs/><w:color w:val="{NAVY}"/><w:sz w:val="72"/><w:szCs w:val="72"/>'),
        para_style("Subtitle", "Subtitle",
                   f'<w:pBdr><w:bottom w:val="single" w:sz="12" w:space="8" w:color="{BLUE}"/></w:pBdr>'
                   '<w:spacing w:after="360"/>',
                   f'<w:color w:val="{BLUE}"/><w:sz w:val="40"/><w:szCs w:val="40"/>'),
        para_style("CoverNote", "Cover Note", '<w:spacing w:after="240"/>',
                   f'<w:color w:val="{MUTED}"/><w:sz w:val="24"/><w:szCs w:val="24"/>'),
        para_style("CoverText", "Cover Text", '<w:spacing w:after="160" w:line="300" w:lineRule="auto"/>',
                   '<w:sz w:val="23"/><w:szCs w:val="23"/>'),
        para_style("Heading1", "heading 1",
                   '<w:keepNext/><w:keepLines/><w:pageBreakBefore/>'
                   f'<w:pBdr><w:bottom w:val="single" w:sz="8" w:space="4" w:color="{BLUE}"/></w:pBdr>'
                   '<w:spacing w:before="0" w:after="240"/><w:outlineLvl w:val="0"/>',
                   f'<w:b/><w:bCs/><w:color w:val="{NAVY}"/><w:sz w:val="36"/><w:szCs w:val="36"/>'),
        para_style("Heading2", "heading 2",
                   '<w:keepNext/><w:keepLines/><w:spacing w:before="320" w:after="120"/>'
                   '<w:outlineLvl w:val="1"/>',
                   f'<w:b/><w:bCs/><w:color w:val="{BLUE}"/><w:sz w:val="28"/><w:szCs w:val="28"/>'),
        para_style("Heading3", "heading 3",
                   '<w:keepNext/><w:keepLines/><w:spacing w:before="240" w:after="80"/>'
                   '<w:outlineLvl w:val="2"/>',
                   f'<w:b/><w:bCs/><w:color w:val="{BLUE}"/><w:sz w:val="24"/><w:szCs w:val="24"/>'),
        para_style("TOCHeading", "TOC Heading",
                   '<w:keepNext/><w:pageBreakBefore/><w:spacing w:before="0" w:after="240"/>',
                   f'<w:b/><w:bCs/><w:color w:val="{NAVY}"/><w:sz w:val="36"/><w:szCs w:val="36"/>'),
        para_style("TOC1", "toc 1", f'{right_tab}<w:spacing w:before="100" w:after="40"/>',
                   "<w:b/><w:bCs/>", extra='<w:uiPriority w:val="39"/>'),
        para_style("TOC2", "toc 2", f'{right_tab}<w:spacing w:after="20"/><w:ind w:left="240"/>',
                   '<w:sz w:val="20"/><w:szCs w:val="20"/>', extra='<w:uiPriority w:val="39"/>'),
        para_style("TOCNote", "TOC Note", '<w:spacing w:before="240"/>',
                   f'<w:i/><w:iCs/><w:color w:val="{MUTED}"/><w:sz w:val="18"/><w:szCs w:val="18"/>'),
        para_style("ListParagraph", "List Paragraph", '<w:spacing w:after="60"/>'),
        para_style("Code", "Code",
                   f'<w:keepLines/><w:pBdr>{code_borders}</w:pBdr>'
                   f'<w:shd w:val="clear" w:color="auto" w:fill="{CODE_FILL}"/>'
                   '<w:spacing w:before="0" w:after="0" w:line="240" w:lineRule="auto"/>'
                   '<w:ind w:left="115" w:right="115"/>',
                   font("Consolas") + '<w:noProof/><w:sz w:val="16"/><w:szCs w:val="16"/>'),
        para_style("Spacer", "Spacer", '<w:spacing w:before="0" w:after="0" w:line="240" w:lineRule="auto"/>',
                   '<w:sz w:val="14"/><w:szCs w:val="14"/>'),
        para_style("Note", "Note",
                   f'<w:pBdr><w:left w:val="single" w:sz="24" w:space="8" w:color="{BLUE}"/></w:pBdr>'
                   f'<w:shd w:val="clear" w:color="auto" w:fill="{NOTE_FILL}"/>'
                   '<w:spacing w:before="120" w:after="200"/><w:ind w:left="180"/>'),
        para_style("TableText", "Table Text", '<w:spacing w:before="20" w:after="20" w:line="252" w:lineRule="auto"/>',
                   '<w:sz w:val="19"/><w:szCs w:val="19"/>'),
        para_style("Footer", "footer",
                   f'<w:pBdr><w:top w:val="single" w:sz="4" w:space="4" w:color="{BORDER}"/></w:pBdr>'
                   f'<w:tabs><w:tab w:val="right" w:pos="{TEXT_W}"/></w:tabs><w:spacing w:after="0"/>',
                   f'<w:color w:val="{MUTED}"/><w:sz w:val="16"/><w:szCs w:val="16"/>'),
        '<w:style w:type="character" w:styleId="InlineCode"><w:name w:val="Inline Code"/>'
        '<w:basedOn w:val="DefaultParagraphFont"/><w:qFormat/><w:rPr>' + font("Consolas")
        + '<w:noProof/><w:color w:val="24292F"/><w:sz w:val="19"/><w:szCs w:val="19"/>'
        '<w:shd w:val="clear" w:color="auto" w:fill="EEF0F3"/></w:rPr></w:style>',
        '<w:style w:type="character" w:styleId="Hyperlink"><w:name w:val="Hyperlink"/>'
        '<w:basedOn w:val="DefaultParagraphFont"/><w:uiPriority w:val="99"/><w:unhideWhenUsed/>'
        '<w:rPr><w:color w:val="0563C1"/><w:u w:val="single"/></w:rPr></w:style>',
        '<w:style w:type="table" w:styleId="GuideTable"><w:name w:val="Guide Table"/>'
        '<w:basedOn w:val="TableNormal"/><w:uiPriority w:val="59"/>'
        '<w:pPr><w:spacing w:after="0" w:line="240" w:lineRule="auto"/></w:pPr>'
        f"<w:tblPr><w:tblBorders>{table_borders}</w:tblBorders>"
        '<w:tblCellMar><w:top w:w="40" w:type="dxa"/><w:left w:w="100" w:type="dxa"/>'
        '<w:bottom w:w="40" w:type="dxa"/><w:right w:w="100" w:type="dxa"/></w:tblCellMar>'
        "</w:tblPr></w:style>",
    ]
    return f'{XML_HEAD}<w:styles xmlns:w="{W_NS}">{"".join(styles)}</w:styles>'


def footer_xml() -> str:
    """footer1.xml: "MyAssistent · Project Guide" on the left, "Page X of Y" on the right."""
    def field(instruction: str) -> str:
        """A Word field such as PAGE (this page's number) or NUMPAGES (the page count)."""
        return f'<w:fldSimple w:instr=" {instruction} "><w:r><w:t>1</w:t></w:r></w:fldSimple>'

    return (f'{XML_HEAD}<w:ftr xmlns:w="{W_NS}" xmlns:r="{R_NS}"><w:p><w:pPr><w:pStyle w:val="Footer"/></w:pPr>'
            '<w:r><w:t xml:space="preserve">MyAssistent · Project Guide</w:t></w:r><w:r><w:tab/></w:r>'
            '<w:r><w:t xml:space="preserve">Page </w:t></w:r>' + field("PAGE")
            + '<w:r><w:t xml:space="preserve"> of </w:t></w:r>' + field("NUMPAGES")
            + "</w:p></w:ftr>")


def settings_xml() -> str:
    """settings.xml: zoom, tab stops and "behave like a modern Word"."""
    return (f'{XML_HEAD}<w:settings xmlns:w="{W_NS}">'
            '<w:zoom w:percent="100"/><w:defaultTabStop w:val="720"/>'
            '<w:characterSpacingControl w:val="doNotCompress"/>'
            '<w:compat><w:compatSetting w:name="compatibilityMode" '
            'w:uri="http://schemas.microsoft.com/office/word" w:val="15"/></w:compat>'
            "</w:settings>")


def content_types_xml() -> str:
    """[Content_Types].xml: what kind of data each part of the zip holds."""
    base = "application/vnd.openxmlformats-officedocument"
    overrides = {
        "/word/document.xml": f"{base}.wordprocessingml.document.main+xml",
        "/word/styles.xml": f"{base}.wordprocessingml.styles+xml",
        "/word/numbering.xml": f"{base}.wordprocessingml.numbering+xml",
        "/word/settings.xml": f"{base}.wordprocessingml.settings+xml",
        "/word/footer1.xml": f"{base}.wordprocessingml.footer+xml",
        "/docProps/core.xml": "application/vnd.openxmlformats-package.core-properties+xml",
        "/docProps/app.xml": f"{base}.extended-properties+xml",
    }
    parts = "".join(f'<Override PartName="{name}" ContentType="{kind}"/>' for name, kind in overrides.items())
    return (f"{XML_HEAD}"
            '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
            '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
            '<Default Extension="xml" ContentType="application/xml"/>'
            f"{parts}</Types>")


def root_rels_xml() -> str:
    """_rels/.rels: where the main document and the file properties are."""
    return (f"{XML_HEAD}"
            f'<Relationships xmlns="{REL_NS}">'
            f'<Relationship Id="rId1" Type="{REL_TYPE}/officeDocument" Target="word/document.xml"/>'
            '<Relationship Id="rId2" Type="http://schemas.openxmlformats.org/package/2006/relationships/'
            'metadata/core-properties" Target="docProps/core.xml"/>'
            f'<Relationship Id="rId3" Type="{REL_TYPE}/extended-properties" Target="docProps/app.xml"/>'
            "</Relationships>")


def core_xml(title: str) -> str:
    """docProps/core.xml: title, author and dates shown in File > Info."""
    now = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    return (f"{XML_HEAD}"
            '<cp:coreProperties xmlns:cp="http://schemas.openxmlformats.org/package/2006/metadata/core-properties" '
            'xmlns:dc="http://purl.org/dc/elements/1.1/" xmlns:dcterms="http://purl.org/dc/terms/" '
            'xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance">'
            f"<dc:title>{xml_text(title)}</dc:title><dc:creator>MyAssistent</dc:creator>"
            f'<dcterms:created xsi:type="dcterms:W3CDTF">{now}</dcterms:created>'
            f'<dcterms:modified xsi:type="dcterms:W3CDTF">{now}</dcterms:modified>'
            "</cp:coreProperties>")


def app_xml() -> str:
    """docProps/app.xml: which program made the file."""
    return (f"{XML_HEAD}"
            '<Properties xmlns="http://schemas.openxmlformats.org/officeDocument/2006/extended-properties">'
            "<Application>MyAssistent docs builder</Application></Properties>")


def write_docx(blocks: list[Block], parser: Parser, target: Path, version: str) -> Path:
    """Write the .docx file. It is written to a temporary name first, so a failure never leaves half a file."""
    writer = Writer(blocks, parser, version)
    document = writer.body()  # first, so the web links are collected for document_rels()
    title = next((plain_text(b.text) for b in blocks if b.kind == "title"), "Project Guide")
    parts = {
        "[Content_Types].xml": content_types_xml(),
        "_rels/.rels": root_rels_xml(),
        "docProps/core.xml": core_xml(title),
        "docProps/app.xml": app_xml(),
        "word/document.xml": document,
        "word/styles.xml": styles_xml(),
        "word/numbering.xml": writer.numbering(),
        "word/settings.xml": settings_xml(),
        "word/footer1.xml": footer_xml(),
        "word/_rels/document.xml.rels": writer.document_rels(),
    }
    temp = target.with_suffix(".tmp")
    with zipfile.ZipFile(temp, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, content in parts.items():
            archive.writestr(name, content.encode("utf-8"))
    temp.replace(target)
    return target
