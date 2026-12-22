"""Database setup.

One SQLite file (data/assistant.db) holds tasks, emails, document details,
conversations and the tool-call log. SQLite needs no server: it is just a file.
"""

from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime

from sqlalchemy import create_engine, event
from sqlalchemy.engine import Engine
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from assistant.config import get_settings


class Base(DeclarativeBase):
    """Parent class of every table (see models.py)."""


_engine: Engine | None = None
_session_factory: sessionmaker | None = None


def now() -> datetime:
    """Current local time, to the second. The app is single-user, so no time zones."""
    return datetime.now().replace(microsecond=0)


def get_engine() -> Engine:
    """Open the database (and create the tables) the first time it is needed."""
    global _engine, _session_factory
    if _engine is None:
        settings = get_settings()
        settings.ensure_dirs()
        engine = create_engine(
            f"sqlite:///{settings.db_path.as_posix()}",
            connect_args={"check_same_thread": False},
        )

        @event.listens_for(engine, "connect")
        def _sqlite_pragmas(dbapi_connection, _record):  # noqa: ANN001
            """Turn on foreign keys and WAL mode (safer with several readers) for each connection."""
            cursor = dbapi_connection.cursor()
            cursor.execute("PRAGMA foreign_keys=ON")
            cursor.execute("PRAGMA journal_mode=WAL")
            cursor.close()

        from assistant import models  # noqa: F401  (importing registers the tables)

        Base.metadata.create_all(engine)
        _engine = engine
        _session_factory = sessionmaker(bind=engine, expire_on_commit=False)
    return _engine


@contextmanager
def session_scope() -> Iterator[Session]:
    """Give a database session; save on success, undo everything on error."""
    get_engine()
    assert _session_factory is not None
    session = _session_factory()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def reset_engine() -> None:
    """Forget the open database. Tests use this to switch to a temporary folder."""
    global _engine, _session_factory
    if _engine is not None:
        _engine.dispose()
    _engine = None
    _session_factory = None
