from collections.abc import Generator

import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.schemas.research import ResearchResult
from app.services.tavily_research import (
    TavilyAPIError,
    TavilyAuthenticationError,
    TavilyNetworkError,
    TavilyNotConfiguredError,
    TavilyRateLimitError,
    TavilyResearchService,
    TavilyResponseError,
    TavilyTimeoutError,
    get_tavily_research_service,
)

pytestmark = pytest.mark.usefixtures("bypass_auth")


def valid_result() -> ResearchResult:
    return ResearchResult(
        title="Example article",
        url="https://example.com/article",
        content="Relevant extracted information",
        score=0.92,
        published_date="2026-10-01",
    )


class StubTavilyService:
    def __init__(
        self,
        results: list[ResearchResult] | None = None,
        error=None,
    ) -> None:
        self.results = results or []
        self.error = error
        self.received_query: str | None = None
        self.received_max_results: int | None = None

    def search(
        self,
        query: str,
        max_results: int | None = None,
    ) -> list[ResearchResult]:
        self.received_query = query
        self.received_max_results = max_results
        if self.error is not None:
            raise self.error
        return self.results


@pytest.fixture()
def research_client() -> Generator[tuple[TestClient, dict], None, None]:
    holder: dict[str, object] = {}

    def override_get_tavily_research_service() -> object:
        return holder["service"]

    app.dependency_overrides[get_tavily_research_service] = (
        override_get_tavily_research_service
    )

    with TestClient(app) as client:
        yield client, holder

    app.dependency_overrides.clear()


def test_research_endpoint_returns_structured_results(research_client) -> None:
    client, holder = research_client
    service = StubTavilyService(results=[valid_result()])
    holder["service"] = service

    response = client.post(
        "/api/research/search",
        json={
            "query": "Latest artificial intelligence trends in education",
            "max_results": 5,
        },
    )

    assert response.status_code == 200
    assert response.json() == {
        "query": "Latest artificial intelligence trends in education",
        "results": [
            {
                "title": "Example article",
                "url": "https://example.com/article",
                "content": "Relevant extracted information",
                "score": 0.92,
                "published_date": "2026-10-01",
            }
        ],
        "total_results": 1,
    }
    assert service.received_query == (
        "Latest artificial intelligence trends in education"
    )
    assert service.received_max_results == 5


def test_research_endpoint_returns_empty_results(research_client) -> None:
    client, holder = research_client
    holder["service"] = StubTavilyService()

    response = client.post(
        "/api/research/search",
        json={"query": "A query with no sources"},
    )

    assert response.status_code == 200
    assert response.json() == {
        "query": "A query with no sources",
        "results": [],
        "total_results": 0,
    }


def test_research_endpoint_rejects_blank_query(research_client) -> None:
    client, holder = research_client
    holder["service"] = StubTavilyService()

    response = client.post("/api/research/search", json={"query": "   "})

    assert response.status_code == 422


@pytest.mark.parametrize("max_results", [0, 11])
def test_research_endpoint_rejects_invalid_max_results(
    research_client,
    max_results: int,
) -> None:
    client, holder = research_client
    holder["service"] = StubTavilyService()

    response = client.post(
        "/api/research/search",
        json={"query": "AI trends", "max_results": max_results},
    )

    assert response.status_code == 422


def test_research_endpoint_rejects_oversized_query(research_client) -> None:
    client, holder = research_client
    holder["service"] = StubTavilyService()

    response = client.post(
        "/api/research/search",
        json={"query": "a" * 2001},
    )

    assert response.status_code == 422


@pytest.mark.parametrize(
    ("error", "status_code", "detail"),
    [
        (
            TavilyNotConfiguredError(),
            503,
            "Tavily API is not configured.",
        ),
        (
            TavilyAuthenticationError(),
            502,
            "Tavily API credentials are invalid.",
        ),
        (
            TavilyRateLimitError(),
            429,
            "Tavily rate limit exceeded. Please try again later.",
        ),
        (
            TavilyTimeoutError(),
            504,
            "Tavily request timed out.",
        ),
        (
            TavilyResponseError(),
            502,
            "Tavily returned an invalid search response.",
        ),
        (
            TavilyNetworkError(),
            502,
            "Could not reach Tavily.",
        ),
        (
            TavilyAPIError(),
            502,
            "Tavily API request failed.",
        ),
    ],
)
def test_research_endpoint_maps_tavily_errors(
    research_client,
    error,
    status_code: int,
    detail: str,
) -> None:
    client, holder = research_client
    holder["service"] = StubTavilyService(error=error)

    response = client.post(
        "/api/research/search",
        json={"query": "AI trends"},
    )

    assert response.status_code == status_code
    assert response.json() == {"detail": detail}


def test_tavily_service_dependency_raises_with_placeholder_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "app.services.tavily_research.settings.tavily_api_key",
        "your_tavily_api_key_here",
    )

    with pytest.raises(TavilyNotConfiguredError):
        TavilyResearchService()
