from __future__ import annotations

import asyncio
import logging
import sys
from contextlib import suppress

from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from psycopg.rows import dict_row
from psycopg_pool import AsyncConnectionPool
from sqlalchemy.engine import make_url

logger = logging.getLogger(__name__)

PROACTOR_LOOP_MESSAGE = (
    "Async PostgreSQL checkpointing cannot run on the Windows ProactorEventLoop. "
    "Start uvicorn with "
    "--loop app.core.event_loop:selector_loop_factory."
)


class WorkflowCheckpointError(RuntimeError):
    """Raised when workflow checkpoint storage cannot be used."""


class WorkflowCheckpointConfigurationError(WorkflowCheckpointError):
    """Raised when workflow checkpoint configuration is missing or invalid."""


class WorkflowCheckpointInitializationError(WorkflowCheckpointError):
    """Raised when workflow checkpoint storage cannot be initialized."""


def ensure_compatible_event_loop() -> None:
    if sys.platform != "win32":
        return
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        return
    if isinstance(loop, asyncio.ProactorEventLoop):
        raise WorkflowCheckpointConfigurationError(PROACTOR_LOOP_MESSAGE)


def prepare_checkpointer_conninfo(database_url: str) -> str:
    if not database_url or not database_url.strip():
        raise WorkflowCheckpointConfigurationError("DATABASE_URL is not configured.")

    try:
        url = make_url(database_url)
    except Exception as exc:
        raise WorkflowCheckpointConfigurationError("DATABASE_URL is invalid.") from exc

    if not url.drivername.startswith("postgres"):
        raise WorkflowCheckpointConfigurationError(
            "DATABASE_URL must use a PostgreSQL driver."
        )

    url = url.set(drivername="postgresql")

    if url.host and url.host.lower().endswith(".neon.tech"):
        if "sslmode" not in url.query:
            url = url.update_query_dict({"sslmode": "require"})

    return url.render_as_string(hide_password=False)


class WorkflowCheckpointManager:
    def __init__(
        self,
        pool: AsyncConnectionPool,
        checkpointer: AsyncPostgresSaver,
    ) -> None:
        self.pool = pool
        self.checkpointer = checkpointer
        self._closed = False

    @classmethod
    async def open(
        cls,
        database_url: str,
        *,
        min_size: int = 1,
        max_size: int = 5,
        timeout_seconds: float = 10.0,
    ) -> "WorkflowCheckpointManager":
        if min_size < 1 or max_size < min_size:
            raise WorkflowCheckpointConfigurationError(
                "Workflow checkpoint pool sizes are invalid."
            )
        if timeout_seconds <= 0:
            raise WorkflowCheckpointConfigurationError(
                "Workflow checkpoint timeout must be positive."
            )

        ensure_compatible_event_loop()
        conninfo = prepare_checkpointer_conninfo(database_url)
        pool = AsyncConnectionPool(
            conninfo=conninfo,
            min_size=min_size,
            max_size=max_size,
            timeout=timeout_seconds,
            open=False,
            name="instagram-workflow-checkpoint",
            check=AsyncConnectionPool.check_connection,
            kwargs={
                "autocommit": True,
                "prepare_threshold": 0,
                "row_factory": dict_row,
            },
        )

        try:
            await pool.open(wait=True, timeout=timeout_seconds)
            checkpointer = AsyncPostgresSaver(pool)
            await checkpointer.setup()
        except Exception as exc:
            with suppress(Exception):
                await pool.close()
            logger.error(
                "Workflow checkpoint initialization failed: %s",
                type(exc).__name__,
            )
            raise WorkflowCheckpointInitializationError(
                "Workflow checkpoint storage could not be initialized."
            ) from exc

        return cls(pool=pool, checkpointer=checkpointer)

    async def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        await self.pool.close()
