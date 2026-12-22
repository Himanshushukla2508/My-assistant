"""Logging: messages go to the terminal and to logs/assistant.log."""

import logging
from logging.handlers import RotatingFileHandler

from assistant.config import Settings, get_settings

_configured = False


def configure_logging(settings: Settings | None = None) -> None:
    """Set up logging once. Calling it again does nothing."""
    global _configured
    if _configured:
        return
    settings = settings or get_settings()
    settings.log_dir.mkdir(parents=True, exist_ok=True)

    level = getattr(logging, settings.log_level, logging.INFO)
    formatter = logging.Formatter("%(asctime)s %(levelname)-7s %(name)s: %(message)s")

    logger = logging.getLogger("assistant")
    logger.setLevel(level)

    file_handler = RotatingFileHandler(
        settings.log_dir / "assistant.log", maxBytes=2_000_000, backupCount=3, encoding="utf-8"
    )
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    # Other libraries are chatty; only show their warnings.
    for name in ("httpx", "httpcore", "chromadb", "sentence_transformers", "urllib3"):
        logging.getLogger(name).setLevel(logging.WARNING)

    _configured = True
