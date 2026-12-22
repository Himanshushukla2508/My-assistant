"""Print a web page to PDF with Microsoft Edge or Google Chrome, and read page numbers back.

Edge and Chrome can run "headless" (without a window) and save any page as a
PDF. Windows 10/11 always has Edge, so nothing extra is needed there. On Linux
or macOS, install Chrome or Chromium.

Reading page numbers: in the PDF Edge/Chrome makes, every link target (here:
each heading the contents page links to) is listed with the page it is on.
read_link_target_pages() reads that list, so the contents page can show the
right page numbers. It only understands PDFs made by Edge/Chrome; for any other
PDF it returns an empty result.
"""

import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path


def find_browser() -> str | None:
    """The path of Edge or Chrome on this computer, or None if neither is found."""
    names = ["msedge", "google-chrome", "google-chrome-stable", "chromium", "chromium-browser", "chrome"]
    for name in names:
        found = shutil.which(name)
        if found:
            return found
    folders = [os.environ.get("ProgramFiles(x86)", ""), os.environ.get("ProgramFiles", ""),
               os.environ.get("LOCALAPPDATA", "")]
    candidates = [Path(folder) / "Microsoft" / "Edge" / "Application" / "msedge.exe" for folder in folders if folder]
    candidates += [Path(folder) / "Google" / "Chrome" / "Application" / "chrome.exe" for folder in folders if folder]
    candidates += [Path("/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge"),
                   Path("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome")]
    for path in candidates:
        if path.is_file():
            return str(path)
    return None


def print_to_pdf(browser: str, html_file: Path, pdf_file: Path, timeout: int = 180) -> None:
    """Open the HTML file in a hidden browser and save it as a PDF (with a bookmarks outline)."""
    pdf_file.unlink(missing_ok=True)
    # A fresh, empty browser profile, so your own browser windows and settings are never touched.
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as profile:
        command = [
            browser,
            "--headless=new",
            "--disable-gpu",
            "--no-first-run",
            "--no-default-browser-check",
            f"--user-data-dir={profile}",
            "--no-pdf-header-footer",           # no date/URL printed at the page edges
            "--generate-pdf-document-outline",  # bookmarks panel in PDF readers
            f"--print-to-pdf={pdf_file}",
            html_file.resolve().as_uri(),
        ]
        subprocess.run(command, check=True, timeout=timeout, capture_output=True)
    if not pdf_file.is_file() or pdf_file.stat().st_size == 0:
        raise RuntimeError(f"The browser did not create {pdf_file}")


def _xref_offsets(data: bytes) -> dict[int, int]:
    """Where each object starts in the file, from the PDF's cross-reference table."""
    start = int(re.findall(rb"startxref\s+(\d+)", data)[-1])
    lines = data[start:].split(b"\n")
    if lines[0].strip() != b"xref":
        raise ValueError("unsupported PDF layout")
    offsets: dict[int, int] = {}
    row = 1
    while True:
        header = lines[row].split()
        if len(header) != 2:  # the "trailer" line ends the table
            break
        first, count = int(header[0]), int(header[1])
        for number in range(first, first + count):
            row += 1
            offset, _generation, kind = lines[row].split()
            if kind == b"n":
                offsets[number] = int(offset)
        row += 1
    return offsets


def _pdf_name(raw: bytes) -> str:
    """A PDF name with its #xx escapes decoded: b"a#2Db" -> "a-b"."""
    return re.sub(rb"#([0-9A-Fa-f]{2})", lambda m: bytes([int(m.group(1), 16)]), raw).decode("utf-8", "replace")


def read_link_target_pages(pdf_file: Path) -> dict[str, int]:
    """Page number of every link target in a PDF made by Edge/Chrome: {"6-workflows": 14, ...}."""
    data = pdf_file.read_bytes()
    try:
        offsets = _xref_offsets(data)

        def body(number: int) -> bytes:
            """The text of one PDF object."""
            start = offsets[number]
            return data[start:data.index(b"endobj", start)]

        trailer = data[data.rindex(b"trailer"):]
        catalog = body(int(re.search(rb"/Root\s+(\d+) 0 R", trailer).group(1)))

        # The pages, in order: walk the page tree from its root.
        pages: list[int] = []

        def walk(number: int) -> None:
            """Add the pages under this node of the page tree, in order."""
            node = body(number)
            kids = re.search(rb"/Kids\s*\[([^\]]*)\]", node)
            if kids:
                for kid in re.findall(rb"(\d+) 0 R", kids.group(1)):
                    walk(int(kid))
            else:
                pages.append(number)

        walk(int(re.search(rb"/Pages\s+(\d+) 0 R", catalog).group(1)))
        page_of = {number: index for index, number in enumerate(pages, start=1)}

        # The named link targets: /name [page_object 0 R /XYZ x y zoom]
        dests = body(int(re.search(rb"/Dests\s+(\d+) 0 R", catalog).group(1)))
        result = {}
        for name, page_ref in re.findall(rb"/([^\s/\[\]<>()]+)\s*\[\s*(\d+) 0 R", dests):
            if int(page_ref) in page_of:
                result[_pdf_name(name)] = page_of[int(page_ref)]
        return result
    except (AttributeError, IndexError, KeyError, ValueError):
        return {}  # not a PDF layout we understand: the contents simply stay without page numbers
