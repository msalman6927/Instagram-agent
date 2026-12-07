from __future__ import annotations

import asyncio
from typing import Any
from uuid import uuid4

import pytest
from langgraph.checkpoint.memory import InMemorySaver

from app.agents.content_workflow import (
    ContentWorkflowRuntime,
    WorkflowNotFoundError,
    WorkflowNotResumableError,
    WorkflowStateError,
    WorkflowThreadExistsError,
)
from app.schemas.content_plan import ContentPlan
from app.schemas.research import ResearchResult
from app.services.gemini import GeminiAPIError
from app.services.tavily_research import (
    TavilyAccessDeniedError,
    TavilyAPIError,
)


def valid_result() -> ResearchResult:
    return ResearchResult(
        title="AI in universities",
        url="https://example.com/ai-universities",
        content="Universities are adopting AI tools for teaching and research.",
        score=0.93,
        published_date="2026-10-01",
    )


def valid_plan() -> ContentPlan:
    return ContentPlan(
        topic="AI in university education",
        target_audience="University students",
        content_angle="Practical applications of AI in education",
        content_type="carousel",
        visual_concept="Modern university learning environment",
        key_points=[
            "Personalized learning",
            "Research assistance",
            "Administrative automation",
        ],
        suggested_caption_direction="Educational and engaging",
        suggested_tone="Informative",
    )


class StubResearchService:
    def __init__(
        self,
        results: list[ResearchResult] | None = None,
        error: Exception | None = None,
    ) -> None:
        self.results = results or []
        self.error = error
        self.received_queries: list[str] = []
        self.closed = False

    def search(
        self,
        query: str,
        max_results: int | None = None,
    ) -> list[ResearchResult]:
        self.received_queries.append(query)
        if self.error is not None:
            raise self.error
        return self.results

    def close(self) -> None:
        self.closed = True


class StubPlanningService:
    def __init__(
        self,
        plan: ContentPlan | None = None,
        error: Exception | None = None,
        fail_times: int = 0,
    ) -> None:
        self.plan = plan
        self.error = error
        self.fail_times = fail_times
        self.received_prompts: list[str] = []
        self.closed = False

    def generate_content_plan(self, prompt: str) -> ContentPlan:
        self.received_prompts.append(prompt)
        should_fail = self.error is not None and (
            self.fail_times == 0 or len(self.received_prompts) <= self.fail_times
        )
        if should_fail:
            raise self.error
        assert self.plan is not None
        return self.plan

    def close(self) -> None:
        self.closed = True


def make_runtime(
    research_service: StubResearchService,
    planning_service: StubPlanningService,
    checkpointer: Any | None = None,
) -> ContentWorkflowRuntime:
    return ContentWorkflowRuntime(
        checkpointer or InMemorySaver(),
        research_service_factory=lambda: research_service,
        planning_service_factory=lambda: planning_service,
    )


def run(coro):
    return asyncio.run(coro)


def test_successful_workflow_completes() -> None:
    research = StubResearchService(results=[valid_result()])
    planning = StubPlanningService(plan=valid_plan())
    runtime = make_runtime(research, planning)

    result = run(runtime.start_workflow("AI in university education"))

    assert result["workflow_status"] == "completed"
    assert result["current_step"] == "completed"
    assert result["error_message"] is None
    assert result["content_plan"]["topic"] == "AI in university education"
    assert len(result["research_results"]) == 1
    assert result["research_results"][0]["url"] == valid_result().url
    assert research.received_queries == ["AI in university education"]
    assert research.closed is True
    assert planning.closed is True


def test_research_results_are_passed_to_gemini() -> None:
    research = StubResearchService(results=[valid_result()])
    planning = StubPlanningService(plan=valid_plan())
    runtime = make_runtime(research, planning)

    run(runtime.start_workflow("Create a post about AI in university education"))

    assert len(planning.received_prompts) == 1
    prompt = planning.received_prompts[0]
    assert "Create a post about AI in university education" in prompt
    assert valid_result().title in prompt
    assert valid_result().url in prompt
    assert valid_result().content in prompt
    assert "Do not invent sources" in prompt


def test_empty_research_results_end_workflow_without_planning() -> None:
    research = StubResearchService(results=[])
    planning = StubPlanningService(plan=valid_plan())
    runtime = make_runtime(research, planning)

    result = run(runtime.start_workflow("A topic with no sources"))

    assert result["workflow_status"] == "no_research_results"
    assert result["current_step"] == "no_research_results"
    assert result["research_results"] == []
    assert result["content_plan"] is None
    assert result["error_message"] == "No relevant research results were found."
    assert planning.received_prompts == []


def test_tavily_failure_stops_workflow_before_planning() -> None:
    research = StubResearchService(error=TavilyAPIError())
    planning = StubPlanningService(plan=valid_plan())
    runtime = make_runtime(research, planning)

    result = run(runtime.start_workflow("A topic that fails research"))

    assert result["workflow_status"] == "research_failed"
    assert result["current_step"] == "research_failed"
    assert result["research_results"] == []
    assert result["content_plan"] is None
    assert result["error_code"] == "tavily_error"
    assert result["error_message"] == "Tavily API request failed."
    assert planning.received_prompts == []


def test_tavily_access_denied_stops_workflow_before_planning() -> None:
    research = StubResearchService(error=TavilyAccessDeniedError())
    planning = StubPlanningService(plan=valid_plan())
    runtime = make_runtime(research, planning)

    result = run(runtime.start_workflow("A topic that is access denied"))

    assert result["workflow_status"] == "research_failed"
    assert result["current_step"] == "research_failed"
    assert result["research_results"] == []
    assert result["content_plan"] is None
    assert result["error_code"] == "tavily_access_denied"
    assert result["error_message"] == "Tavily API access was denied."
    assert planning.received_prompts == []


def test_gemini_failure_preserves_completed_research() -> None:
    research = StubResearchService(results=[valid_result()])
    planning = StubPlanningService(error=GeminiAPIError())
    runtime = make_runtime(research, planning)

    result = run(runtime.start_workflow("AI in university education"))

    assert result["workflow_status"] == "planning_failed"
    assert result["current_step"] == "planning_failed"
    assert result["content_plan"] is None
    assert result["research_results"] == [
        valid_result().model_dump(mode="json")
    ]
    assert result["error_code"] == "gemini_error"
    assert result["error_message"] == "Gemini API request failed."


def test_checkpoint_is_created_and_retrievable_by_thread_id() -> None:
    research = StubResearchService(results=[valid_result()])
    planning = StubPlanningService(plan=valid_plan())
    runtime = make_runtime(research, planning)

    started = run(runtime.start_workflow("AI in university education"))
    thread_id = started["thread_id"]

    config = {"configurable": {"thread_id": thread_id}}
    snapshot = run(runtime.graph.aget_state(config))
    assert snapshot.created_at is not None
    assert snapshot.values["thread_id"] == thread_id
    assert snapshot.values["workflow_status"] == "completed"

    retrieved = run(runtime.get_workflow(thread_id))
    assert retrieved["thread_id"] == thread_id
    assert retrieved["content_plan"]["topic"] == "AI in university education"


def test_unknown_thread_id_raises_not_found() -> None:
    runtime = make_runtime(
        StubResearchService(results=[valid_result()]),
        StubPlanningService(plan=valid_plan()),
    )

    with pytest.raises(WorkflowNotFoundError):
        run(runtime.get_workflow(uuid4()))


def test_blank_prompt_is_rejected() -> None:
    runtime = make_runtime(
        StubResearchService(results=[valid_result()]),
        StubPlanningService(plan=valid_plan()),
    )

    with pytest.raises(WorkflowStateError):
        run(runtime.start_workflow("   "))


def test_existing_thread_id_cannot_be_reused() -> None:
    research = StubResearchService(results=[valid_result()])
    planning = StubPlanningService(plan=valid_plan())
    runtime = make_runtime(research, planning)

    started = run(runtime.start_workflow("AI in university education"))

    with pytest.raises(WorkflowThreadExistsError):
        run(
            runtime.start_workflow(
                "A different prompt",
                thread_id=started["thread_id"],
            )
        )


def test_resume_after_gemini_failure_retries_only_planning() -> None:
    research = StubResearchService(results=[valid_result()])
    planning = StubPlanningService(
        plan=valid_plan(),
        error=GeminiAPIError(),
        fail_times=1,
    )
    runtime = make_runtime(research, planning)

    started = run(runtime.start_workflow("AI in university education"))
    assert started["workflow_status"] == "planning_failed"
    assert len(research.received_queries) == 1
    assert len(planning.received_prompts) == 1

    resumed, was_resumed, message = run(
        runtime.resume_workflow(started["thread_id"])
    )

    assert was_resumed is True
    assert resumed["workflow_status"] == "completed"
    assert resumed["content_plan"]["topic"] == "AI in university education"
    assert len(research.received_queries) == 1
    assert len(planning.received_prompts) == 2
    assert message == "Workflow resumed from the preserved research checkpoint."


def test_completed_workflow_is_not_resumed_again() -> None:
    research = StubResearchService(results=[valid_result()])
    planning = StubPlanningService(plan=valid_plan())
    runtime = make_runtime(research, planning)

    started = run(runtime.start_workflow("AI in university education"))
    values, was_resumed, message = run(
        runtime.resume_workflow(started["thread_id"])
    )

    assert was_resumed is False
    assert values["workflow_status"] == "completed"
    assert message == "Workflow already completed; nothing to resume."
    assert len(research.received_queries) == 1
    assert len(planning.received_prompts) == 1


def test_no_research_workflow_is_not_resumable() -> None:
    research = StubResearchService(results=[])
    planning = StubPlanningService(plan=valid_plan())
    runtime = make_runtime(research, planning)

    started = run(runtime.start_workflow("A topic with no sources"))

    with pytest.raises(WorkflowNotResumableError):
        run(runtime.resume_workflow(started["thread_id"]))
