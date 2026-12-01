from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.engine import Engine

from app.database.session import get_optional_engine
from app.main import app


def test_database_health_returns_connected(client: TestClient) -> None:
    response = client.get("/api/database/health")

    assert response.status_code == 200
    assert response.json() == {"status": "healthy", "database": "connected"}


def test_database_health_returns_503_when_not_configured() -> None:
    def override_get_optional_engine() -> None:
        return None

    app.dependency_overrides[get_optional_engine] = override_get_optional_engine

    try:
        with TestClient(app) as client:
            response = client.get("/api/database/health")
    finally:
        app.dependency_overrides.clear()

    assert response.status_code == 503
    assert response.json() == {
        "status": "unhealthy",
        "database": "not_configured",
    }


def test_database_health_returns_503_when_connection_fails(tmp_path) -> None:
    broken_engine = create_engine(f"sqlite:///{tmp_path}")

    def override_get_optional_engine() -> Engine:
        return broken_engine

    app.dependency_overrides[get_optional_engine] = override_get_optional_engine

    try:
        with TestClient(app) as client:
            response = client.get("/api/database/health")
    finally:
        app.dependency_overrides.clear()
        broken_engine.dispose()

    assert response.status_code == 503
    assert response.json() == {
        "status": "unhealthy",
        "database": "unavailable",
    }
