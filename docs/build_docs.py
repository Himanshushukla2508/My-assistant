"""Build the Word and PDF copies of the project guide from its Markdown original.

    docs/PROJECT_GUIDE.md  ->  docs/PROJECT_GUIDE.docx  and  docs/PROJECT_GUIDE.pdf

Run it from the project folder (any Python 3.10+, no packages needed):

    python docs/build_docs.py            Word and PDF
    python docs/build_docs.py --no-pdf   Word only

The PDF is printed by Microsoft Edge or Google Chrome running without a window
(Edge is part of Windows 10/11). It is printed twice: the first print shows on
which page each section lands, and the second print writes those page numbers
into the contents page.
"""

import argparse
import re
import sys
import tempfile
from pathlib import Path

DOCS = Path(__file__).resolve().parent
ROOT = DOCS.parent
SOURCE = DOCS / "PROJECT_GUIDE.md"
DOCX = DOCS / "PROJECT_GUIDE.docx"
PDF = DOCS / "PROJECT_GUIDE.pdf"

sys.path.insert(0, str(DOCS))  # so "import builder" finds docs/builder/

from builder.html import make_html  # noqa: E402
from builder.markdown import Parser, headings  # noqa: E402
from builder.pdf import find_browser, print_to_pdf, read_link_target_pages  # noqa: E402
from builder.word import write_docx  # noqa: E402


def project_version() -> str:
    """The app's version number, read from assistant/__init__.py (empty if not found)."""
    try:
        text = (ROOT / "assistant" / "__init__.py").read_text(encoding="utf-8")
    except OSError:
        return ""
    match = re.search(r'__version__\s*=\s*"([^"]+)"', text)
    return match.group(1) if match else ""


def build_pdf(blocks: list, parser: Parser, version: str, browser: str) -> list[str]:
    """Print the PDF twice (see the top of this file). Returns sections whose page could not be found."""
    anchors = [slug for _level, _text, slug in headings(blocks)]
    with tempfile.TemporaryDirectory() as folder:
        page_file = Path(folder) / "guide.html"
        pages: dict[str, int] = {}
        for _attempt in range(3):  # normally 2 prints; a 3rd only if numbers moved a section to another page
            page_file.write_text(make_html(blocks, parser, version, pages), encoding="utf-8")
            print_to_pdf(browser, page_file, PDF)
            found = read_link_target_pages(PDF)
            if found == pages:
                break
            pages = found
    return [anchor for anchor in anchors if anchor not in pages]


def main() -> int:
    """Build the files and print where they are."""
    arguments = argparse.ArgumentParser(description="Build the Word and PDF copies of PROJECT_GUIDE.md.")
    arguments.add_argument("--no-pdf", action="store_true", help="only build the Word file")
    options = arguments.parse_args()

    parser = Parser()
    blocks = parser.parse(SOURCE.read_text(encoding="utf-8"))
    version = project_version()

    write_docx(blocks, parser, DOCX, version)
    print(f"Wrote {DOCX}")
    if options.no_pdf:
        return 0

    browser = find_browser()
    if browser is None:
        print("No Microsoft Edge or Google Chrome found, so no PDF was made. "
              "Install one of them, or open the .docx in Word and use File > Save As > PDF.")
        return 1
    missing = build_pdf(blocks, parser, version, browser)
    print(f"Wrote {PDF}")
    if missing:
        print("Note: no page number found for: " + ", ".join(missing))
    return 0


if __name__ == "__main__":
    sys.exit(main())
