from collections.abc import Generator

import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.schemas.content_plan import ContentPlan
from app.services.gemini import (
    GeminiAPIError,
    GeminiNotConfiguredError,
    GeminiRateLimitError,
    GeminiResponseError,
    GeminiService,
    GeminiTimeoutError,
    get_gemini_service,
)

pytestmark = pytest.mark.usefixtures("bypass_auth")


def valid_plan() -> ContentPlan:
    return ContentPlan(
        topic="AI tools for students",
        target_audience="University students",
        content_angle="Useful AI tools for academic productivity",
        content_type="single_image",
        visual_concept="Modern educational technology design",
        key_points=["Research assistance", "Writing assistance", "Productivity"],
        suggested_caption_direction="Educational and engaging",
        suggested_tone="Professional",
    )


class StubGeminiService:
    def __init__(self, plan: ContentPlan | None = None, error=None) -> None:
        self.plan = plan
        self.error = error
        self.received_prompt: str | None = None

    def generate_content_plan(self, prompt: str) -> ContentPlan:
        self.received_prompt = prompt
        if self.error is not None:
            raise self.error
        assert self.plan is not None
        return self.plan


@pytest.fixture()
def gemini_client() -> Generator[tuple[TestClient, dict], None, None]:
    holder: dict[str, object] = {}

    def override_get_gemini_service() -> object:
        return holder["service"]

    app.dependency_overrides[get_gemini_service] = override_get_gemini_service

    with TestClient(app) as client:
        yield client, holder

    app.dependency_overrides.clear()


def test_content_plan_endpoint_returns_structured_plan(gemini_client) -> None:
    client, holder = gemini_client
    holder["service"] = StubGeminiService(plan=valid_plan())

    response = client.post(
        "/api/ai/content-plan",
        json={"prompt": "Create an Instagram post about AI tools for students"},
    )

    assert response.status_code == 200
    body = response.json()
    assert body["topic"] == "AI tools for students"
    assert body["content_type"] == "single_image"
    assert len(body["key_points"]) == 3
    service = holder["service"]
    assert (
        service.received_prompt
        == "Create an Instagram post about AI tools for students"
    )


def test_content_plan_endpoint_rejects_blank_prompt(gemini_client) -> None:
    client, holder = gemini_client
    holder["service"] = StubGeminiService(plan=valid_plan())

    response = client.post("/api/ai/content-plan", json={"prompt": "   "})

    assert response.status_code == 422


def test_content_plan_endpoint_returns_503_when_not_configured(gemini_client) -> None:
    client, holder = gemini_client
    holder["service"] = StubGeminiService(error=GeminiNotConfiguredError())

    response = client.post(
        "/api/ai/content-plan", json={"prompt": "AI tools for students"}
    )

    assert response.status_code == 503
    assert response.json() == {"detail": "Gemini API is not configured."}


def test_content_plan_endpoint_returns_429_for_rate_limit(gemini_client) -> None:
    client, holder = gemini_client
    holder["service"] = StubGeminiService(error=GeminiRateLimitError())

    response = client.post(
        "/api/ai/content-plan", json={"prompt": "AI tools for students"}
    )

    assert response.status_code == 429
    assert response.json() == {
        "detail": "Gemini rate limit exceeded. Please try again later."
    }


def test_content_plan_endpoint_returns_504_for_timeout(gemini_client) -> None:
    client, holder = gemini_client
    holder["service"] = StubGeminiService(error=GeminiTimeoutError())

    response = client.post(
        "/api/ai/content-plan", json={"prompt": "AI tools for students"}
    )

    assert response.status_code == 504
    assert response.json() == {"detail": "Gemini request timed out."}


def test_content_plan_endpoint_returns_502_for_invalid_response(
    gemini_client,
) -> None:
    client, holder = gemini_client
    holder["service"] = StubGeminiService(error=GeminiResponseError())

    response = client.post(
        "/api/ai/content-plan", json={"prompt": "AI tools for students"}
    )

    assert response.status_code == 502
    assert response.json() == {
        "detail": "Gemini returned an invalid content plan."
    }


def test_content_plan_endpoint_returns_502_for_api_error(gemini_client) -> None:
    client, holder = gemini_client
    holder["service"] = StubGeminiService(error=GeminiAPIError())

    response = client.post(
        "/api/ai/content-plan", json={"prompt": "AI tools for students"}
    )

    assert response.status_code == 502
    assert response.json() == {"detail": "Gemini API request failed."}


def test_gemini_service_dependency_raises_with_placeholder_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "app.services.gemini.settings.gemini_api_key",
        "your_gemini_api_key_here",
    )

    with pytest.raises(GeminiNotConfiguredError):
        GeminiService()
