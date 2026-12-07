import json

import pytest
import requests
from tavily import errors as tavily_errors

from app.services.tavily_research import (
    TavilyAccessDeniedError,
    TavilyAPIError,
    TavilyAuthenticationError,
    TavilyNetworkError,
    TavilyNotConfiguredError,
    TavilyRateLimitError,
    TavilyResearchService,
    TavilyResponseError,
    TavilyTimeoutError,
    is_tavily_configured,
)


def result_payload(**overrides) -> dict:
    payload = {
        "title": "Example article",
        "url": "https://example.com/article",
        "content": "Relevant extracted information",
        "score": 0.92,
    }
    payload.update(overrides)
    return payload


def search_payload(results: list | None = None) -> dict:
    return {
        "query": "latest AI trends",
        "results": [] if results is None else results,
        "response_time": 0.42,
        "request_id": "request-123",
    }


class FakeTavilyClient:
    def __init__(self, response=None, errors=None) -> None:
        self.response = response
        self.errors = list(errors or [])
        self.calls: list[dict] = []
        self.closed = False

    def search(self, **kwargs):
        self.calls.append(kwargs)
        if self.errors:
            error = self.errors.pop(0)
            if error is not None:
                raise error
        return self.response

    def close(self) -> None:
        self.closed = True


def build_service(client, **overrides) -> TavilyResearchService:
    options = {
        "api_key": "test-key",
        "search_depth": "basic",
        "default_max_results": 5,
        "timeout_seconds": 20,
        "client": client,
    }
    options.update(overrides)
    return TavilyResearchService(**options)


def http_error(status_code: int) -> requests.HTTPError:
    response = requests.Response()
    response.status_code = status_code
    return requests.HTTPError(f"{status_code} error", response=response)


def test_tavily_service_requires_api_key() -> None:
    with pytest.raises(TavilyNotConfiguredError):
        TavilyResearchService(api_key="")


def test_tavily_service_rejects_placeholder_api_key() -> None:
    with pytest.raises(TavilyNotConfiguredError):
        TavilyResearchService(api_key="your_tavily_api_key_here")


def test_is_tavily_configured() -> None:
    assert is_tavily_configured("tvly-real-looking-key")
    assert not is_tavily_configured(None)
    assert not is_tavily_configured("")
    assert not is_tavily_configured("your_tavily_api_key_here")


def test_search_returns_normalized_results() -> None:
    fake_client = FakeTavilyClient(
        response=search_payload([result_payload(published_date="2026-10-01")])
    )
    service = build_service(fake_client)

    results = service.search("latest AI trends")

    assert len(results) == 1
    assert results[0].title == "Example article"
    assert results[0].url == "https://example.com/article"
    assert results[0].score == 0.92
    assert results[0].published_date == "2026-10-01"
    assert fake_client.calls == [
        {
            "query": "latest AI trends",
            "search_depth": "basic",
            "max_results": 5,
            "include_raw_content": False,
            "include_answer": False,
            "timeout": 20,
        }
    ]


def test_search_trims_query_and_accepts_custom_max_results() -> None:
    fake_client = FakeTavilyClient(response=search_payload())
    service = build_service(fake_client)

    service.search("  latest AI trends  ", max_results=3)

    assert fake_client.calls[0]["query"] == "latest AI trends"
    assert fake_client.calls[0]["max_results"] == 3


def test_search_handles_empty_results() -> None:
    fake_client = FakeTavilyClient(response=search_payload())
    service = build_service(fake_client)

    assert service.search("latest AI trends") == []


@pytest.mark.parametrize("max_results", [0, 11])
def test_search_rejects_invalid_max_results(max_results: int) -> None:
    fake_client = FakeTavilyClient(response=search_payload())
    service = build_service(fake_client)

    with pytest.raises(ValueError):
        service.search("latest AI trends", max_results=max_results)

    assert fake_client.calls == []


def test_search_rejects_blank_query() -> None:
    fake_client = FakeTavilyClient(response=search_payload())
    service = build_service(fake_client)

    with pytest.raises(ValueError):
        service.search("   ")

    assert fake_client.calls == []


def test_search_handles_invalid_credentials_without_retry() -> None:
    fake_client = FakeTavilyClient(
        errors=[tavily_errors.InvalidAPIKeyError("invalid key")]
    )
    service = build_service(fake_client)

    with pytest.raises(TavilyAuthenticationError):
        service.search("latest AI trends")

    assert len(fake_client.calls) == 1


def test_search_handles_rate_limit_without_retry() -> None:
    fake_client = FakeTavilyClient(
        errors=[tavily_errors.UsageLimitExceededError("rate limited")]
    )
    service = build_service(fake_client)

    with pytest.raises(TavilyRateLimitError):
        service.search("latest AI trends")

    assert len(fake_client.calls) == 1


def test_search_handles_transport_rate_limit_without_retry() -> None:
    fake_client = FakeTavilyClient(errors=[http_error(429)])
    service = build_service(fake_client)

    with pytest.raises(TavilyRateLimitError):
        service.search("latest AI trends")

    assert len(fake_client.calls) == 1


def test_search_handles_transport_unauthorized_as_authentication() -> None:
    fake_client = FakeTavilyClient(errors=[http_error(401)])
    service = build_service(fake_client)

    with pytest.raises(TavilyAuthenticationError):
        service.search("latest AI trends")

    assert len(fake_client.calls) == 1


@pytest.mark.parametrize("status_code", [403, 432, 433])
def test_search_handles_transport_forbidden_as_access_denied(
    status_code: int,
) -> None:
    fake_client = FakeTavilyClient(errors=[http_error(status_code)])
    service = build_service(fake_client)

    with pytest.raises(TavilyAccessDeniedError):
        service.search("latest AI trends")

    assert len(fake_client.calls) == 1


def test_search_handles_sdk_forbidden_as_access_denied() -> None:
    fake_client = FakeTavilyClient(
        errors=[tavily_errors.ForbiddenError("forbidden")]
    )
    service = build_service(fake_client)

    with pytest.raises(TavilyAccessDeniedError):
        service.search("latest AI trends")

    assert len(fake_client.calls) == 1


def test_search_with_configured_key_uses_key_without_auth_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_client = FakeTavilyClient(
        response=search_payload([result_payload()])
    )
    received: list[dict] = []

    def factory(**kwargs):
        received.append(kwargs)
        return fake_client

    monkeypatch.setattr(
        "app.services.tavily_research.TavilyClient",
        factory,
    )
    service = TavilyResearchService(
        api_key="tvly-valid-looking-key",
        search_depth="basic",
        default_max_results=5,
        timeout_seconds=20,
    )

    results = service.search("latest AI trends")

    assert len(results) == 1
    assert received == [{"api_key": "tvly-valid-looking-key"}]


def test_search_handles_sdk_timeout_without_retry() -> None:
    fake_client = FakeTavilyClient(errors=[tavily_errors.TimeoutError(20)])
    service = build_service(fake_client)

    with pytest.raises(TavilyTimeoutError):
        service.search("latest AI trends")

    assert len(fake_client.calls) == 1


def test_search_handles_transport_timeout_without_retry() -> None:
    fake_client = FakeTavilyClient(
        errors=[requests.exceptions.ReadTimeout("timed out")]
    )
    service = build_service(fake_client)

    with pytest.raises(TavilyTimeoutError):
        service.search("latest AI trends")

    assert len(fake_client.calls) == 1


def test_search_retries_connection_failure_once() -> None:
    fake_client = FakeTavilyClient(
        response=search_payload([result_payload()]),
        errors=[requests.exceptions.ConnectionError("connection failed"), None],
    )
    service = build_service(fake_client)

    results = service.search("latest AI trends")

    assert len(results) == 1
    assert len(fake_client.calls) == 2


def test_search_fails_after_bounded_connection_retries() -> None:
    fake_client = FakeTavilyClient(
        errors=[
            requests.exceptions.ConnectionError("connection failed"),
            requests.exceptions.ConnectionError("connection failed"),
        ]
    )
    service = build_service(fake_client)

    with pytest.raises(TavilyNetworkError):
        service.search("latest AI trends")

    assert len(fake_client.calls) == 2


def test_search_retries_retryable_http_status_once() -> None:
    fake_client = FakeTavilyClient(
        response=search_payload([result_payload()]),
        errors=[http_error(503), None],
    )
    service = build_service(fake_client)

    results = service.search("latest AI trends")

    assert len(results) == 1
    assert len(fake_client.calls) == 2


def test_search_stops_after_bounded_http_retries() -> None:
    fake_client = FakeTavilyClient(errors=[http_error(500), http_error(500)])
    service = build_service(fake_client)

    with pytest.raises(TavilyAPIError):
        service.search("latest AI trends")

    assert len(fake_client.calls) == 2


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"results": "not-a-list"},
        {"results": ["not-an-object"]},
        {"results": [{"title": "Missing URL", "content": "Text", "score": 0.5}]},
    ],
)
def test_search_rejects_unexpected_response_shapes(payload: dict) -> None:
    fake_client = FakeTavilyClient(response=payload)
    service = build_service(fake_client)

    with pytest.raises(TavilyResponseError):
        service.search("latest AI trends")


def test_search_rejects_invalid_json_response() -> None:
    fake_client = FakeTavilyClient(
        errors=[json.JSONDecodeError("bad json", "not-json", 0)]
    )
    service = build_service(fake_client)

    with pytest.raises(TavilyResponseError):
        service.search("latest AI trends")


def test_search_closes_owned_client(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_client = FakeTavilyClient(
        response=search_payload([result_payload()])
    )
    monkeypatch.setattr(
        "app.services.tavily_research.TavilyClient",
        lambda **kwargs: fake_client,
    )
    service = TavilyResearchService(
        api_key="test-key",
        search_depth="basic",
        default_max_results=5,
        timeout_seconds=20,
    )

    service.search("latest AI trends")

    assert fake_client.closed is True
    assert service._client is None
