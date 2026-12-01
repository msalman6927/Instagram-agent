from __future__ import annotations

import logging
from collections.abc import Generator
from functools import lru_cache

from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine, make_url
from sqlalchemy.orm import Session, sessionmaker

from app.core.config import settings

logger = logging.getLogger(__name__)


class DatabaseConfigurationError(RuntimeError):
    """Raised when the database connection is missing or invalid."""


def prepare_database_url(database_url: str) -> str:
    url = make_url(database_url)

    if url.drivername in {"postgres", "postgresql"}:
        url = url.set(drivername="postgresql+psycopg")

    if url.host and url.host.endswith(".neon.tech") and "sslmode" not in url.query:
        url = url.update_query_dict({"sslmode": "require"})

    return url.render_as_string(hide_password=False)


def create_database_engine(database_url: str) -> Engine:
    return create_engine(prepare_database_url(database_url), pool_pre_ping=True)


@lru_cache(maxsize=1)
def get_engine() -> Engine:
    if not settings.database_url or not settings.database_url.strip():
        raise DatabaseConfigurationError("DATABASE_URL is not configured.")

    try:
        return create_database_engine(settings.database_url)
    except DatabaseConfigurationError:
        raise
    except Exception as exc:
        raise DatabaseConfigurationError("DATABASE_URL is invalid.") from exc


@lru_cache(maxsize=1)
def get_session_factory() -> sessionmaker[Session]:
    return sessionmaker(bind=get_engine(), autoflush=False, expire_on_commit=False)


def get_db() -> Generator[Session, None, None]:
    session_factory = get_session_factory()
    with session_factory() as session:
        try:
            yield session
        except Exception:
            session.rollback()
            raise


def get_optional_engine() -> Engine | None:
    try:
        return get_engine()
    except DatabaseConfigurationError:
        return None


def check_database_connection(engine: Engine) -> None:
    with engine.connect() as connection:
        connection.execute(text("SELECT 1"))
