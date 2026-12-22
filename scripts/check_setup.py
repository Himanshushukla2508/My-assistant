"""Check that everything MyAssistent needs is installed and reachable.

Run from the project folder (with the virtual environment active, or through it):
    .venv\\Scripts\\python.exe scripts\\check_setup.py            (Windows)
    .venv/bin/python scripts/check_setup.py                     (Linux/macOS)

Add --embeddings to also load the embedding model (downloads ~90 MB the first time).
"""

import argparse
import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

OK, WARN, FAIL = "[ OK ]", "[WARN]", "[FAIL]"
failures = 0


def report(status: str, message: str) -> None:
    """Print one result line and count the failures."""
    global failures
    if status == FAIL:
        failures += 1
    print(f"{status} {message}")


def check_python() -> None:
    """Is the Python version one the AI packages support?"""
    major, minor = sys.version_info[:2]
    version = f"{major}.{minor}"
    if (major, minor) < (3, 10):
        report(FAIL, f"Python {version}: version 3.10 or newer is needed (3.12 recommended).")
    elif (major, minor) > (3, 13):
        report(WARN, f"Python {version}: some AI packages may not support it yet. 3.12 is recommended.")
    else:
        report(OK, f"Python {version}")


def check_packages(backend: str) -> None:
    """Is every needed package installed? (Only looks; does not import them.)"""
    packages = {
        "ollama": "ollama",
        "pydantic": "pydantic",
        "sqlalchemy": "SQLAlchemy",
        "dotenv": "python-dotenv",
        "dateparser": "dateparser",
        "pypdf": "pypdf",
        "chromadb": "chromadb",
        "streamlit": "streamlit",
    }
    if backend == "sentence-transformers":
        packages["sentence_transformers"] = "sentence-transformers"
        packages["torch"] = "torch"
    for module, name in packages.items():
        if importlib.util.find_spec(module) is None:
            report(FAIL, f"Package '{name}' is not installed (run the setup script).")
        else:
            report(OK, f"Package '{name}'")


def check_folders(settings) -> None:
    """Can we create and write to the data folder?"""
    try:
        settings.ensure_dirs()
        probe = settings.data_dir / ".write_test"
        probe.write_text("ok", encoding="utf-8")
        probe.unlink()
        report(OK, f"Data folder is writable: {settings.data_dir}")
    except OSError as exc:
        report(FAIL, f"Cannot write to {settings.data_dir}: {exc}")


def check_ollama(settings) -> None:
    """Is Ollama running, and is the chat model downloaded?"""
    if importlib.util.find_spec("ollama") is None:
        return
    from assistant.llm import OllamaLLM

    status = OllamaLLM(settings).health()
    report(OK if status["ok"] else FAIL, status["message"])
    if status.get("models"):
        print("       Installed models: " + ", ".join(status["models"]))


def check_embeddings() -> None:
    """Load the embedding model and turn one sentence into a vector."""
    try:
        from assistant.documents.embeddings import get_embedder

        embedder = get_embedder()
        vector = embedder.embed_query("hello world")
        report(OK, f"Embedding model works ({embedder.name}, {len(vector)} numbers per text)")
    except Exception as exc:
        report(FAIL, f"Embedding model failed: {exc}")


def main() -> int:
    """Run every check. Returns 0 if all is well, 1 if something failed."""
    parser = argparse.ArgumentParser(description="Check the MyAssistent setup.")
    parser.add_argument("--embeddings", action="store_true", help="also load the embedding model")
    args = parser.parse_args()

    print("MyAssistent setup check\n")
    check_python()
    try:
        from assistant.config import get_settings

        settings = get_settings()
        report(OK, f"Settings loaded (chat model: {settings.chat_model}, embeddings: {settings.embedding_backend})")
    except Exception as exc:
        report(FAIL, f"Settings could not be loaded: {exc}")
        return 1
    check_packages(settings.embedding_backend)
    check_folders(settings)
    check_ollama(settings)
    if args.embeddings:
        check_embeddings()
    else:
        print(f"{WARN} Embedding model not checked (add --embeddings to check it).")

    print()
    if failures:
        print(f"{failures} problem(s) found. See README.md > Troubleshooting.")
        return 1
    print("Everything looks good. Start the app with the run script.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
