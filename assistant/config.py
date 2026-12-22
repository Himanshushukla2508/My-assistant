"""Application settings.

Every setting has a default. Change one by adding a line to the `.env` file in
the project folder (copy `.env.example` to start) or by setting an environment
variable with the same name. The whole app reads settings through get_settings().
"""

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv

# The project folder (the one that contains app.py).
PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _env_str(name: str, default: str) -> str:
    """Read a text setting. Missing or empty means: use the default."""
    value = os.getenv(name)
    return value.strip() if value is not None and value.strip() else default


def _env_int(name: str, default: int) -> int:
    """Read a whole-number setting, with a clear error if it is not a number."""
    value = os.getenv(name)
    if value is None or not value.strip():
        return default
    try:
        return int(value.strip())
    except ValueError as exc:
        raise ValueError(f"{name} must be a whole number, got {value!r}") from exc


def _env_float(name: str, default: float) -> float:
    """Read a decimal-number setting, with a clear error if it is not a number."""
    value = os.getenv(name)
    if value is None or not value.strip():
        return default
    try:
        return float(value.strip())
    except ValueError as exc:
        raise ValueError(f"{name} must be a number, got {value!r}") from exc


def _env_bool(name: str, default: bool) -> bool:
    """Read a yes/no setting: 1, true, yes and on mean yes; anything else means no."""
    value = os.getenv(name)
    if value is None or not value.strip():
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _env_path(name: str, default: str) -> Path:
    """Read a folder setting. A relative path is taken inside the project folder."""
    path = Path(_env_str(name, default)).expanduser()
    return path if path.is_absolute() else PROJECT_ROOT / path


@dataclass(frozen=True)
class Settings:
    """All settings of the app in one read-only object."""

    # Ollama / language model
    ollama_host: str
    chat_model: str
    disable_thinking: bool
    num_ctx: int
    temperature: float
    llm_timeout: float

    # Embeddings
    embedding_backend: str
    embedding_model: str
    embedding_device: str
    ollama_embedding_model: str

    # Documents
    chunk_size: int
    chunk_overlap: int
    top_k: int
    summary_section_chars: int
    max_upload_mb: int

    # Agent
    router_mode: str
    history_messages: int
    max_tool_rounds: int

    # Personal
    date_order: str
    user_name: str

    # Storage and logs
    data_dir: Path
    log_dir: Path
    log_level: str

    @property
    def uploads_dir(self) -> Path:
        """Folder where copies of uploaded PDFs are kept."""
        return self.data_dir / "uploads"

    @property
    def chroma_dir(self) -> Path:
        """Folder of the Chroma vector database."""
        return self.data_dir / "chroma"

    @property
    def db_path(self) -> Path:
        """The SQLite database file."""
        return self.data_dir / "assistant.db"

    def ensure_dirs(self) -> None:
        """Create the data, uploads, Chroma and log folders if they are missing."""
        for folder in (self.data_dir, self.uploads_dir, self.chroma_dir, self.log_dir):
            folder.mkdir(parents=True, exist_ok=True)


def load_settings() -> Settings:
    """Read settings from the environment and the .env file, then check them."""
    load_dotenv(PROJECT_ROOT / ".env", override=False)
    settings = Settings(
        ollama_host=_env_str("OLLAMA_HOST", "http://localhost:11434"),
        chat_model=_env_str("ASSISTANT_CHAT_MODEL", "qwen3:4b"),
        disable_thinking=_env_bool("ASSISTANT_DISABLE_THINKING", True),
        num_ctx=_env_int("ASSISTANT_NUM_CTX", 4096),
        temperature=_env_float("ASSISTANT_TEMPERATURE", 0.2),
        llm_timeout=_env_float("ASSISTANT_LLM_TIMEOUT", 300.0),
        embedding_backend=_env_str("ASSISTANT_EMBEDDING_BACKEND", "sentence-transformers").lower(),
        embedding_model=_env_str("ASSISTANT_EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"),
        embedding_device=_env_str("ASSISTANT_EMBEDDING_DEVICE", "cpu"),
        ollama_embedding_model=_env_str("ASSISTANT_OLLAMA_EMBEDDING_MODEL", "nomic-embed-text"),
        chunk_size=_env_int("ASSISTANT_CHUNK_SIZE", 800),
        chunk_overlap=_env_int("ASSISTANT_CHUNK_OVERLAP", 120),
        top_k=_env_int("ASSISTANT_TOP_K", 4),
        summary_section_chars=_env_int("ASSISTANT_SUMMARY_SECTION_CHARS", 6000),
        max_upload_mb=_env_int("ASSISTANT_MAX_UPLOAD_MB", 50),
        router_mode=_env_str("ASSISTANT_ROUTER_MODE", "hybrid").lower(),
        history_messages=_env_int("ASSISTANT_HISTORY_MESSAGES", 8),
        max_tool_rounds=_env_int("ASSISTANT_MAX_TOOL_ROUNDS", 3),
        date_order=_env_str("ASSISTANT_DATE_ORDER", "DMY").upper(),
        user_name=_env_str("ASSISTANT_USER_NAME", ""),
        data_dir=_env_path("ASSISTANT_DATA_DIR", "data"),
        log_dir=_env_path("ASSISTANT_LOG_DIR", "logs"),
        log_level=_env_str("ASSISTANT_LOG_LEVEL", "INFO").upper(),
    )
    _validate(settings)
    return settings


def _validate(settings: Settings) -> None:
    """Stop early, with a clear message, if a setting has an impossible value."""
    if settings.embedding_backend not in {"sentence-transformers", "ollama"}:
        raise ValueError("ASSISTANT_EMBEDDING_BACKEND must be 'sentence-transformers' or 'ollama'.")
    if settings.router_mode not in {"hybrid", "llm", "keywords"}:
        raise ValueError("ASSISTANT_ROUTER_MODE must be 'hybrid', 'llm' or 'keywords'.")
    if settings.chunk_size < 200:
        raise ValueError("ASSISTANT_CHUNK_SIZE should be at least 200 characters.")
    if not 0 <= settings.chunk_overlap < settings.chunk_size:
        raise ValueError("ASSISTANT_CHUNK_OVERLAP must be 0 or more and smaller than ASSISTANT_CHUNK_SIZE.")
    if settings.top_k < 1:
        raise ValueError("ASSISTANT_TOP_K must be at least 1.")
    if settings.date_order not in {"DMY", "MDY", "YMD"}:
        raise ValueError("ASSISTANT_DATE_ORDER must be DMY, MDY or YMD.")


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """The settings for this run (read once, then reused)."""
    return load_settings()
