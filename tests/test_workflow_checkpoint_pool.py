from __future__ import annotations

from typing import Any

import pytest
from psycopg_pool import AsyncConnectionPool as RealAsyncConnectionPool

from app.core.event_loop import run_async
from app.database import checkpoint as checkpoint_module
from app.database.checkpoint import WorkflowCheckpointManager


class FakeAsyncConnectionPool:
    check_connection = staticmethod(RealAsyncConnectionPool.check_connection)
    instances: list["FakeAsyncConnectionPool"] = []

    def __init__(self, **kwargs: Any) -> None:
        self.kwargs = kwargs
        self.open_calls: list[tuple[bool, float]] = []
        self.close_calls = 0
        self.__class__.instances.append(self)

    async def open(self, *, wait: bool = False, timeout: float = 30.0) -> None:
        self.open_calls.append((wait, timeout))

    async def close(self) -> None:
        self.close_calls += 1


class FakeAsyncPostgresSaver:
    def __init__(self, pool: FakeAsyncConnectionPool) -> None:
        self.pool = pool
        self.setup_calls = 0

    async def setup(self) -> None:
        self.setup_calls += 1


@pytest.fixture()
def fake_pool_classes(monkeypatch: pytest.MonkeyPatch) -> type[FakeAsyncConnectionPool]:
    FakeAsyncConnectionPool.instances.clear()
    monkeypatch.setattr(
        checkpoint_module,
        "AsyncConnectionPool",
        FakeAsyncConnectionPool,
    )
    monkeypatch.setattr(
        checkpoint_module,
        "AsyncPostgresSaver",
        FakeAsyncPostgresSaver,
    )
    return FakeAsyncConnectionPool


def test_checkpoint_pool_uses_checkout_health_check(
    fake_pool_classes: type[FakeAsyncConnectionPool],
) -> None:
    async def scenario() -> None:
        manager = await WorkflowCheckpointManager.open(
            "postgresql://user:password@localhost:5432/testdb",
            min_size=1,
            max_size=5,
            timeout_seconds=10.0,
        )

        pool = manager.pool
        assert isinstance(pool, fake_pool_classes)
        assert pool.kwargs["check"] is RealAsyncConnectionPool.check_connection
        assert pool.kwargs["check"] is not RealAsyncConnectionPool.check
        assert pool.open_calls == [(True, 10.0)]
        assert isinstance(manager.checkpointer, FakeAsyncPostgresSaver)
        assert manager.checkpointer.setup_calls == 1

        await manager.close()
        assert pool.close_calls == 1

        await manager.close()
        assert pool.close_calls == 1

    run_async(scenario())
