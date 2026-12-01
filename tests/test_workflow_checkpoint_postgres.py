from __future__ import annotations

import os
from typing import TypedDict
from uuid import uuid4

import pytest
from langgraph.graph import END, START, StateGraph

from app.core.config import settings
from app.core.event_loop import run_async
from app.database.checkpoint import WorkflowCheckpointManager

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
