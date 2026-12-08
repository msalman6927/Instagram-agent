from collections.abc import Generator

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, event
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker

from app.core.config import settings
from app.database import models  # noqa: F401
from app.database.base import Base
from app.database.session import get_db, get_optional_engine
from app.main import app


@pytest.fixture(autouse=True)
def disable_workflow_checkpointing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "workflow_checkpoint_enabled", False)
    monkeypatch.setattr(settings, "scheduler_embedded_enabled", False)


@pytest.fixture()
def bypass_auth() -> Generator[None, None, None]:
    """For tests of endpoint behavior, not authentication (see test_auth.py)."""
    from app.core.security import Principal, require_auth

    app.dependency_overrides[require_auth] = lambda: Principal(kind="admin_token")
    try:
        yield
    finally:
        app.dependency_overrides.pop(require_auth, None)


@pytest.fixture()
def admin_token(monkeypatch: pytest.MonkeyPatch) -> str:
    token = "test-admin-token"
    monkeypatch.setattr(settings, "admin_api_token", token)
    return token


@pytest.fixture()
def admin_headers(admin_token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {admin_token}"}


@pytest.fixture()
def db_engine(tmp_path) -> Generator[Engine, None, None]:
    engine = create_engine(
        f"sqlite:///{tmp_path / 'test.db'}",
        connect_args={"check_same_thread": False},
    )

    @event.listens_for(engine, "connect")
    def enable_sqlite_foreign_keys(dbapi_connection, connection_record) -> None:
        cursor = dbapi_connection.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()

    Base.metadata.create_all(engine)

    try:
        yield engine
    finally:
        Base.metadata.drop_all(engine)
        engine.dispose()


@pytest.fixture()
def db_session(db_engine: Engine) -> Generator[Session, None, None]:
    session_factory = sessionmaker(
        bind=db_engine,
        autoflush=False,
        expire_on_commit=False,
    )
    with session_factory() as session:
        yield session


@pytest.fixture()
def client(db_engine: Engine, db_session: Session) -> Generator[TestClient, None, None]:
    def override_get_db() -> Generator[Session, None, None]:
        yield db_session

    def override_get_optional_engine() -> Engine:
        return db_engine

    app.dependency_overrides[get_db] = override_get_db
    app.dependency_overrides[get_optional_engine] = override_get_optional_engine

    with TestClient(app) as test_client:
        yield test_client

    app.dependency_overrides.clear()
