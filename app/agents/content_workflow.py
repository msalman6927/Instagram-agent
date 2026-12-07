from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Any
from uuid import UUID, uuid4

from langgraph.graph import END, START, StateGraph

from app.agents.generation_nodes import (
    GenerationServiceFactory,
    ImageServiceFactory,
    SessionFactory,
    StorageFactory,
    make_content_generation_node,
    make_draft_persistence_node,
    make_image_generation_node,
)
from app.agents.nodes import (
    PlanningServiceFactory,
    ResearchServiceFactory,
    make_content_planning_node,
    make_research_node,
)
from app.agents.routing import (
    route_after_generation,
    route_after_image,
    route_after_planning,
    route_after_research,
)
from app.agents.state import ContentWorkflowState, create_initial_state
from app.services.gemini import get_gemini_service
from app.services.tavily_research import get_tavily_research_service

logger = logging.getLogger(__name__)


class WorkflowError(RuntimeError):
    http_status = 500
    public_message = "Workflow request failed."


class WorkflowUnavailableError(WorkflowError):
    http_status = 503
    public_message = "Workflow checkpointing is unavailable."


class WorkflowThreadExistsError(WorkflowError):
    http_status = 409
    public_message = "A workflow already exists for this thread ID."


class WorkflowNotFoundError(WorkflowError):
    http_status = 404
    public_message = "Workflow not found."


class WorkflowNotResumableError(WorkflowError):
    http_status = 409

    def __init__(self, message: str = "Workflow cannot be resumed.") -> None:
        self.public_message = message
        super().__init__(message)


class WorkflowStateError(WorkflowError):
    http_status = 422
    public_message = "Workflow state is invalid."


class WorkflowExecutionError(WorkflowError):
    http_status = 503
    public_message = "Workflow execution failed."


def build_content_workflow(
    checkpointer: Any,
    *,
    research_service_factory: ResearchServiceFactory = (
        get_tavily_research_service
    ),
    planning_service_factory: PlanningServiceFactory = get_gemini_service,
) -> Any:
    builder = StateGraph(ContentWorkflowState)
    builder.add_node(
        "research",
        make_research_node(research_service_factory),
    )
    builder.add_node(
        "content_planning",
        make_content_planning_node(planning_service_factory),
    )
    builder.add_edge(START, "research")
    builder.add_conditional_edges(
        "research",
        route_after_research,
        {
            "content_planning": "content_planning",
            END: END,
        },
    )
    builder.add_edge("content_planning", END)
    return builder.compile(
        checkpointer=checkpointer,
        name="instagram_content_workflow",
    )


def build_full_content_workflow(
    checkpointer: Any,
    *,
    research_service_factory: ResearchServiceFactory = (
        get_tavily_research_service
    ),
    planning_service_factory: PlanningServiceFactory = get_gemini_service,
    generation_service_factory: GenerationServiceFactory,
    image_service_factory: ImageServiceFactory,
    storage_service_factory: StorageFactory,
    session_factory: SessionFactory,
) -> Any:
    builder = StateGraph(ContentWorkflowState)
    builder.add_node("research", make_research_node(research_service_factory))
    builder.add_node(
        "content_planning",
        make_content_planning_node(
            planning_service_factory,
            completion_status="planning_completed",
            completion_step="planning_complete",
        ),
    )
    builder.add_node(
        "content_generation",
        make_content_generation_node(generation_service_factory),
    )
    builder.add_node(
        "image_generation",
        make_image_generation_node(
            image_service_factory,
            storage_service_factory,
        ),
    )
    builder.add_node(
        "draft_persistence",
        make_draft_persistence_node(session_factory),
    )

    builder.add_edge(START, "research")
    builder.add_conditional_edges(
        "research",
        route_after_research,
        {"content_planning": "content_planning", END: END},
    )
    builder.add_conditional_edges(
        "content_planning",
        route_after_planning,
        {"content_generation": "content_generation", END: END},
    )
    builder.add_conditional_edges(
        "content_generation",
        route_after_generation,
        {"image_generation": "image_generation", END: END},
    )
    builder.add_conditional_edges(
        "image_generation",
        route_after_image,
        {"draft_persistence": "draft_persistence", END: END},
    )
    builder.add_edge("draft_persistence", END)
    return builder.compile(
        checkpointer=checkpointer,
        name="instagram_full_content_workflow",
    )


class ContentWorkflowRuntime:
    def __init__(
        self,
        checkpointer: Any,
        *,
        research_service_factory: ResearchServiceFactory = (
            get_tavily_research_service
        ),
        planning_service_factory: PlanningServiceFactory = get_gemini_service,
        generation_service_factory: GenerationServiceFactory | None = None,
        image_service_factory: ImageServiceFactory | None = None,
        storage_service_factory: StorageFactory | None = None,
        session_factory: SessionFactory | None = None,
    ) -> None:
        self.checkpointer = checkpointer
        self.graph = build_content_workflow(
            checkpointer,
            research_service_factory=research_service_factory,
            planning_service_factory=planning_service_factory,
        )
        self.full_graph = None
        if all(
            factory is not None
            for factory in (
                generation_service_factory,
                image_service_factory,
                storage_service_factory,
                session_factory,
            )
        ):
            self.full_graph = build_full_content_workflow(
                checkpointer,
                research_service_factory=research_service_factory,
                planning_service_factory=planning_service_factory,
                generation_service_factory=generation_service_factory,
                image_service_factory=image_service_factory,
                storage_service_factory=storage_service_factory,
                session_factory=session_factory,
            )

    @staticmethod
    def _config(thread_id: str) -> dict[str, Any]:
        return {"configurable": {"thread_id": thread_id}}

    async def _get_snapshot(self, config: dict[str, Any]) -> Any:
        try:
            return await self.graph.aget_state(config)
        except Exception as exc:
            logger.exception(
                "Workflow checkpoint read failed: %s",
                type(exc).__name__,
            )
            raise WorkflowExecutionError() from exc

    async def _invoke(
        self,
        graph_input: Any,
        config: dict[str, Any],
        graph: Any | None = None,
    ) -> dict[str, Any]:
        target = graph or self.graph
        try:
            result = await target.ainvoke(
                graph_input,
                config,
                durability="sync",
            )
        except WorkflowError:
            raise
        except Exception as exc:
            logger.error(
                "Workflow execution failed: %s",
                type(exc).__name__,
            )
            raise WorkflowExecutionError() from exc

        if not isinstance(result, dict):
            raise WorkflowStateError()
        return result

    async def start_workflow(
        self,
        user_prompt: str,
        thread_id: UUID | str | None = None,
    ) -> dict[str, Any]:
        prompt = user_prompt.strip()
        if not prompt:
            raise WorkflowStateError("Workflow prompt must not be blank.")

        try:
            thread_uuid = (
                thread_id if isinstance(thread_id, UUID) else UUID(str(thread_id))
            ) if thread_id is not None else uuid4()
        except (TypeError, ValueError) as exc:
            raise WorkflowStateError("Thread ID must be a valid UUID.") from exc

        thread_value = str(thread_uuid)
        config = self._config(thread_value)
        snapshot = await self._get_snapshot(config)
        if snapshot.created_at is not None:
            raise WorkflowThreadExistsError()

        initial_state = create_initial_state(thread_value, prompt)
        return await self._invoke(initial_state, config)

    async def start_generation_workflow(
        self,
        user_prompt: str,
        thread_id: UUID | str | None = None,
    ) -> dict[str, Any]:
        if self.full_graph is None:
            raise WorkflowUnavailableError(
                "Full content generation workflow is unavailable."
            )
        prompt = user_prompt.strip()
        if not prompt:
            raise WorkflowStateError("Workflow prompt must not be blank.")

        try:
            thread_uuid = (
                thread_id if isinstance(thread_id, UUID) else UUID(str(thread_id))
            ) if thread_id is not None else uuid4()
        except (TypeError, ValueError) as exc:
            raise WorkflowStateError("Thread ID must be a valid UUID.") from exc

        thread_value = str(thread_uuid)
        config = self._config(thread_value)
        snapshot = await self._get_snapshot(config)
        if snapshot.created_at is not None:
            raise WorkflowThreadExistsError()

        initial_state = create_initial_state(
            thread_value,
            prompt,
            workflow_kind="full",
        )
        return await self._invoke(initial_state, config, self.full_graph)

    async def get_workflow(self, thread_id: UUID | str) -> dict[str, Any]:
        thread_value = str(thread_id)
        config = self._config(thread_value)
        snapshot = await self._get_snapshot(config)
        if snapshot.created_at is None:
            raise WorkflowNotFoundError()
        return dict(snapshot.values)

    async def resume_workflow(
        self,
        thread_id: UUID | str,
    ) -> tuple[dict[str, Any], bool, str | None]:
        thread_value = str(thread_id)
        config = self._config(thread_value)
        snapshot = await self._get_snapshot(config)
        if snapshot.created_at is None:
            raise WorkflowNotFoundError()

        values = dict(snapshot.values)
        status = values.get("workflow_status")
        workflow_kind = values.get("workflow_kind") or "planning"
        graph = self.full_graph if workflow_kind == "full" else self.graph
        if graph is None:
            raise WorkflowUnavailableError(
                "Full content generation workflow is unavailable."
            )

        if status == "completed":
            return values, False, "Workflow already completed; nothing to resume."

        if status == "no_research_results":
            raise WorkflowNotResumableError(
                "Workflow ended without research results and cannot be resumed."
            )

        if status == "research_failed":
            raise WorkflowNotResumableError(
                "Research failed before a usable checkpoint was available. "
                "Start a new workflow."
            )

        async def update_after(node: str, state: dict[str, Any]) -> None:
            try:
                await graph.aupdate_state(config, state, as_node=node)
            except Exception as exc:
                logger.error(
                    "Workflow checkpoint update failed: %s",
                    type(exc).__name__,
                )
                raise WorkflowExecutionError() from exc

        if status == "planning_failed":
            if not values.get("research_results"):
                raise WorkflowNotResumableError(
                    "Workflow research state is missing and cannot be resumed."
                )
            await update_after(
                "research",
                {
                    "workflow_status": "research_completed",
                    "current_step": "research_complete",
                    "error_message": None,
                    "error_code": None,
                },
            )
            result = await self._invoke(None, config, graph)
            return (
                result,
                True,
                "Workflow resumed from the preserved research checkpoint.",
            )

        if status == "generation_failed":
            if not values.get("content_plan"):
                raise WorkflowNotResumableError(
                    "Workflow content plan is missing and cannot be resumed."
                )
            await update_after(
                "content_planning",
                {
                    "workflow_status": "planning_completed",
                    "current_step": "planning_complete",
                    "error_message": None,
                    "error_code": None,
                },
            )
            result = await self._invoke(None, config, graph)
            return (
                result,
                True,
                "Workflow resumed from the preserved content plan.",
            )

        if status == "image_failed":
            if not values.get("generated_content"):
                raise WorkflowNotResumableError(
                    "Workflow generated content is missing and cannot be resumed."
                )
            await update_after(
                "content_generation",
                {
                    "workflow_status": "generation_completed",
                    "current_step": "generation_complete",
                    "error_message": None,
                    "error_code": None,
                },
            )
            result = await self._invoke(None, config, graph)
            return (
                result,
                True,
                "Workflow resumed from the preserved generated content.",
            )

        if status == "draft_save_failed":
            if not values.get("image_path"):
                raise WorkflowNotResumableError(
                    "Workflow image state is missing and cannot be resumed."
                )
            await update_after(
                "image_generation",
                {
                    "workflow_status": "image_completed",
                    "current_step": "image_complete",
                    "error_message": None,
                    "error_code": None,
                },
            )
            result = await self._invoke(None, config, graph)
            return (
                result,
                True,
                "Workflow resumed from the preserved generated image.",
            )

        if snapshot.next:
            result = await self._invoke(None, config, graph)
            return result, True, "Workflow resumed from its latest checkpoint."

        raise WorkflowNotResumableError(
            "Workflow is in a state that cannot be resumed."
        )
