from __future__ import annotations

from collections.abc import Generator
from typing import Any
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient
from langgraph.checkpoint.memory import InMemorySaver

from app.agents.content_workflow import ContentWorkflowRuntime
from app.api.routes.workflows import get_workflow_runtime
from app.main import app
from app.schemas.content_plan import ContentPlan
from app.schemas.research import ResearchResult
from app.services.gemini import GeminiRateLimitError
from app.services.tavily_research import TavilyNotConfiguredError

pytestmark = pytest.mark.usefixtures("bypass_auth")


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
        pass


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
        pass


@pytest.fixture()
def workflow_client() -> Generator[tuple[TestClient, dict[str, Any]], None, None]:
    holder: dict[str, Any] = {
        "research": StubResearchService(results=[valid_result()]),
        "planning": StubPlanningService(plan=valid_plan()),
    }

    def current_research() -> StubResearchService:
        return holder["research"]

    def current_planning() -> StubPlanningService:
        return holder["planning"]

    runtime = ContentWorkflowRuntime(
        InMemorySaver(),
        research_service_factory=current_research,
        planning_service_factory=current_planning,
    )
    holder["runtime"] = runtime

    app.dependency_overrides[get_workflow_runtime] = lambda: runtime

    with TestClient(app) as client:
        yield client, holder

    app.dependency_overrides.clear()


def test_start_workflow_returns_completed_plan(workflow_client) -> None:
    client, _ = workflow_client

    response = client.post(
        "/api/workflows/content-plan",
        json={"prompt": "Create an Instagram content plan about AI in education."},
    )

    assert response.status_code == 200
    body = response.json()
    assert body["workflow_status"] == "completed"
    assert body["user_prompt"] == (
        "Create an Instagram content plan about AI in education."
    )
    assert len(body["research_results"]) == 1
    assert body["content_plan"]["topic"] == "AI in university education"
    assert body["error_message"] is None
    assert body["error_code"] is None


def test_start_workflow_rejects_blank_prompt(workflow_client) -> None:
    client, _ = workflow_client

    response = client.post(
        "/api/workflows/content-plan",
        json={"prompt": "   "},
    )

    assert response.status_code == 422


def test_get_workflow_returns_persisted_state(workflow_client) -> None:
    client, _ = workflow_client

    started = client.post(
        "/api/workflows/content-plan",
        json={"prompt": "AI in education"},
    ).json()

    response = client.get(f"/api/workflows/{started['thread_id']}")

    assert response.status_code == 200
    assert response.json()["thread_id"] == started["thread_id"]
    assert response.json()["workflow_status"] == "completed"


def test_get_unknown_workflow_returns_404(workflow_client) -> None:
    client, _ = workflow_client

    response = client.get(f"/api/workflows/{uuid4()}")

    assert response.status_code == 404
    assert response.json() == {"detail": "Workflow not found."}


def test_resume_completed_workflow_reports_not_resumed(workflow_client) -> None:
    client, _ = workflow_client

    started = client.post(
        "/api/workflows/content-plan",
        json={"prompt": "AI in education"},
    ).json()

    response = client.post(
        f"/api/workflows/{started['thread_id']}/resume",
    )

    assert response.status_code == 200
    body = response.json()
    assert body["resumed"] is False
    assert body["workflow_status"] == "completed"
    assert body["message"] == "Workflow already completed; nothing to resume."


def test_resume_after_gemini_failure_retries_planning(workflow_client) -> None:
    client, holder = workflow_client
    research = StubResearchService(results=[valid_result()])
    planning = StubPlanningService(
        plan=valid_plan(),
        error=GeminiRateLimitError(),
        fail_times=1,
    )
    holder["research"] = research
    holder["planning"] = planning

    started = client.post(
        "/api/workflows/content-plan",
        json={"prompt": "AI in education"},
    )
    assert started.status_code == 429
    thread_id = started.json()["thread_id"]

    response = client.post(f"/api/workflows/{thread_id}/resume")

    assert response.status_code == 200
    body = response.json()
    assert body["resumed"] is True
    assert body["workflow_status"] == "completed"
    assert len(research.received_queries) == 1
    assert len(planning.received_prompts) == 2


def test_resume_no_research_workflow_returns_409(workflow_client) -> None:
    client, holder = workflow_client
    holder["research"] = StubResearchService(results=[])

    started = client.post(
        "/api/workflows/content-plan",
        json={"prompt": "A topic with no sources"},
    ).json()

    response = client.post(f"/api/workflows/{started['thread_id']}/resume")

    assert response.status_code == 409
    assert response.json() == {
        "detail": "Workflow ended without research results and cannot be resumed."
    }


def test_tavily_not_configured_maps_to_503(workflow_client) -> None:
    client, holder = workflow_client
    holder["research"] = StubResearchService(error=TavilyNotConfiguredError())

    response = client.post(
        "/api/workflows/content-plan",
        json={"prompt": "AI in education"},
    )

    assert response.status_code == 503
    body = response.json()
    assert body["workflow_status"] == "research_failed"
    assert body["error_message"] == "Tavily API is not configured."


def test_gemini_rate_limit_maps_to_429(workflow_client) -> None:
    client, holder = workflow_client
    holder["planning"] = StubPlanningService(error=GeminiRateLimitError())

    response = client.post(
        "/api/workflows/content-plan",
        json={"prompt": "AI in education"},
    )

    assert response.status_code == 429
    body = response.json()
    assert body["workflow_status"] == "planning_failed"
    assert body["error_message"] == (
        "Gemini rate limit exceeded. Please try again later."
    )


def test_workflow_endpoint_returns_503_when_checkpointing_unavailable() -> None:
    with TestClient(app) as client:
        response = client.post(
            "/api/workflows/content-plan",
            json={"prompt": "AI in education"},
        )

    assert response.status_code == 503
    assert response.json() == {"detail": "Workflow checkpointing is unavailable."}
