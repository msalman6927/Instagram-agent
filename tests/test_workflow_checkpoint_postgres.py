from __future__ import annotations

import os
from contextlib import suppress
from typing import TypedDict
from uuid import uuid4

import psycopg
import pytest
from langgraph.graph import END, START, StateGraph
from sqlalchemy.engine import make_url

from app.core.config import settings
from app.core.event_loop import run_async
from app.database.checkpoint import (
    WorkflowCheckpointInitializationError,
    WorkflowCheckpointManager,
    prepare_checkpointer_conninfo,
)

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(
        os.environ.get("WORKFLOW_CHECKPOINT_LIVE") != "1",
        reason="Set WORKFLOW_CHECKPOINT_LIVE=1 to run PostgreSQL checkpoint tests.",
    ),
    pytest.mark.skipif(
        not settings.database_url,
        reason="DATABASE_URL is not configured.",
    ),
]


def prepare_direct_test_conninfo(database_url: str) -> str:
    url = make_url(database_url)
    host = url.host or ""
    if "-pooler" not in host.lower():
        return prepare_checkpointer_conninfo(database_url)
    direct_url = url.set(
        host=host.replace("-pooler", "", 1),
        drivername="postgresql",
    )
    return prepare_checkpointer_conninfo(
        direct_url.render_as_string(hide_password=False)
    )


class CheckpointTestState(TypedDict, total=False):
    value: str


def build_test_graph(checkpointer):
    def echo(state: CheckpointTestState) -> CheckpointTestState:
        return CheckpointTestState(value=f"echo:{state['value']}")

    builder = StateGraph(CheckpointTestState)
    builder.add_node("echo", echo)
    builder.add_edge(START, "echo")
    builder.add_edge("echo", END)
    return builder.compile(checkpointer=checkpointer)


def test_checkpoint_survives_manager_restart() -> None:
    async def scenario() -> None:
        thread_id = f"pytest-{uuid4()}"
        config = {"configurable": {"thread_id": thread_id}}

        first = await WorkflowCheckpointManager.open(settings.database_url)
        try:
            graph = build_test_graph(first.checkpointer)
            await graph.ainvoke({"value": "persisted"}, config)
            snapshot = await graph.aget_state(config)
            assert snapshot.created_at is not None
            assert snapshot.values["value"] == "echo:persisted"
        finally:
            await first.close()

        second = await WorkflowCheckpointManager.open(settings.database_url)
        try:
            graph = build_test_graph(second.checkpointer)
            snapshot = await graph.aget_state(config)
            assert snapshot.created_at is not None
            assert snapshot.values["value"] == "echo:persisted"
            await second.checkpointer.adelete_thread(thread_id)
        finally:
            await second.close()

    run_async(scenario())


def test_checkpoint_read_recovers_from_stale_pooled_connection() -> None:
    async def scenario() -> None:
        thread_id = f"pytest-{uuid4()}"
        config = {"configurable": {"thread_id": thread_id}}
        direct_conninfo = prepare_direct_test_conninfo(settings.database_url)

        try:
            manager = await WorkflowCheckpointManager.open(direct_conninfo)
        except WorkflowCheckpointInitializationError as exc:
            pytest.skip(
                f"Direct PostgreSQL endpoint is unavailable: {type(exc).__name__}"
            )

        try:
            graph = build_test_graph(manager.checkpointer)
            await graph.ainvoke({"value": "stale"}, config)

            async with manager.pool.connection() as conn:
                cur = await conn.execute("SELECT pg_backend_pid()")
                row = await cur.fetchone()
            assert row is not None
            target_pid = row["pg_backend_pid"]

            try:
                terminator = await psycopg.AsyncConnection.connect(
                    direct_conninfo,
                    autocommit=True,
                )
            except psycopg.OperationalError as exc:
                pytest.skip(
                    "Independent direct terminator connection is unavailable: "
                    f"{type(exc).__name__}"
                )

            manager.pool.pop_stats()
            try:
                cur = await terminator.execute("SELECT pg_backend_pid()")
                terminator_row = await cur.fetchone()
                assert terminator_row is not None
                if terminator_row[0] == target_pid:
                    pytest.skip(
                        "Terminator connection shares the target backend."
                    )
                cur = await terminator.execute(
                    "SELECT pg_terminate_backend(%s)",
                    (target_pid,),
                )
                result = await cur.fetchone()
            except psycopg.errors.InsufficientPrivilege:
                pytest.skip("Database role cannot terminate its own backend.")
            finally:
                await terminator.close()

            assert result is not None
            if not result[0]:
                pytest.skip("Database did not terminate the target backend.")

            snapshot = await graph.aget_state(config)
            assert snapshot.created_at is not None
            assert snapshot.values["value"] == "echo:stale"
            stats = manager.pool.get_stats()
            assert stats.get("returns_bad", 0) == 0
            assert stats.get("connections_lost", 0) >= 1
        finally:
            with suppress(Exception):
                await manager.checkpointer.adelete_thread(thread_id)
            await manager.close()

    run_async(scenario())
