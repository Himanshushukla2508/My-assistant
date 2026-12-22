"""Upload every PDF in a folder (handy for adding many documents at once).

Usage:
    .venv\\Scripts\\python.exe scripts\\ingest_folder.py "C:\\path\\to\\pdfs"
    .venv/bin/python scripts/ingest_folder.py ~/papers --recursive
"""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from assistant.documents.service import DocumentService  # noqa: E402
from assistant.errors import AssistantError  # noqa: E402
from assistant.logging_setup import configure_logging  # noqa: E402


def main() -> int:
    """Upload each PDF in the folder and print a short report."""
    parser = argparse.ArgumentParser(description="Upload all PDFs in a folder to MyAssistent.")
    parser.add_argument("folder", type=Path)
    parser.add_argument("--recursive", action="store_true", help="also look in sub-folders")
    args = parser.parse_args()

    if not args.folder.is_dir():
        print(f"Not a folder: {args.folder}")
        return 1
    configure_logging()
    pattern = "**/*.pdf" if args.recursive else "*.pdf"
    files = sorted(p for p in args.folder.glob(pattern) if p.is_file())
    if not files:
        print("No PDF files found.")
        return 0

    service = DocumentService()
    added = skipped = failed = 0
    for number, path in enumerate(files, start=1):
        print(f"[{number}/{len(files)}] {path.name} ... ", end="", flush=True)
        try:
            result = service.ingest_path(path)
            if result.already_existed:
                skipped += 1
                print("already uploaded")
            else:
                added += 1
                print(f"ok ({result.document.page_count} pages, {result.document.chunk_count} chunks)")
        except AssistantError as exc:
            failed += 1
            print(f"FAILED: {exc}")
    print(f"\nAdded {added}, already there {skipped}, failed {failed}.")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
