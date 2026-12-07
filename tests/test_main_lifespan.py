from fastapi.testclient import TestClient
from sqlalchemy.orm import sessionmaker

import app.main as main_module
from app.core.config import settings
from app.database.checkpoint import WorkflowCheckpointManager
from app.main import create_app


class _FakeCheckpointManager:
    def __init__(self, checkpointer: object) -> None:
        self.checkpointer = checkpointer

    async def close(self) -> None:
        return None


async def _fake_open(*args: object, **kwargs: object) -> _FakeCheckpointManager:
    return _FakeCheckpointManager(object())


def test_lifespan_wires_sessionmaker_into_workflow_runtime(
    monkeypatch,
) -> None:
    monkeypatch.setattr(settings, "workflow_checkpoint_enabled", True)
    monkeypatch.setattr(
        settings,
        "database_url",
        "postgresql+psycopg://user:password@localhost/test",
    )
    monkeypatch.setattr(WorkflowCheckpointManager, "open", _fake_open)

    factory = sessionmaker()
    monkeypatch.setattr(main_module, "get_session_factory", lambda: factory)

    captured: dict[str, object] = {}

    class SpyRuntime:
        def __init__(self, checkpointer: object, **kwargs: object) -> None:
            captured["checkpointer"] = checkpointer
            captured.update(kwargs)

    monkeypatch.setattr(main_module, "ContentWorkflowRuntime", SpyRuntime)

    application = create_app()
    with TestClient(application) as client:
        assert client.get("/health").status_code == 200
        assert captured["session_factory"] is factory
