from __future__ import annotations

import json
import logging
from typing import Any, Literal

import requests
from pydantic import ValidationError
from tavily import TavilyClient
from tavily import errors as tavily_errors

from app.core.config import settings
from app.schemas.research import ResearchResult

logger = logging.getLogger(__name__)

PLACEHOLDER_API_KEYS = {
    "your_tavily_api_key_here",
    "replace_me",
    "changeme",
}

RETRYABLE_HTTP_STATUSES = {500, 502, 503, 504}
MIN_MAX_RESULTS = 1
MAX_ALLOWED_RESULTS = 10
MAX_QUERY_LENGTH = 2000

_USE_SETTINGS = object()


class TavilyResearchError(RuntimeError):
    http_status = 502
    public_message = "Web research request failed."


class TavilyNotConfiguredError(TavilyResearchError):
    http_status = 503
    public_message = "Tavily API is not configured."


class TavilyAuthenticationError(TavilyResearchError):
    http_status = 502
    public_message = "Tavily API credentials are invalid."


class TavilyAccessDeniedError(TavilyResearchError):
    http_status = 502
    public_message = "Tavily API access was denied."


class TavilyBadRequestError(TavilyResearchError):
    http_status = 502
    public_message = "Tavily rejected the search request."


class TavilyRateLimitError(TavilyResearchError):
    http_status = 429
    public_message = "Tavily rate limit exceeded. Please try again later."


class TavilyTimeoutError(TavilyResearchError):
    http_status = 504
    public_message = "Tavily request timed out."


class TavilyNetworkError(TavilyResearchError):
    http_status = 502
    public_message = "Could not reach Tavily."


class TavilyResponseError(TavilyResearchError):
    http_status = 502
    public_message = "Tavily returned an invalid search response."


class TavilyAPIError(TavilyResearchError):
    http_status = 502
    public_message = "Tavily API request failed."


def is_tavily_configured(api_key: object = _USE_SETTINGS) -> bool:
    key = settings.tavily_api_key if api_key is _USE_SETTINGS else api_key
    if not isinstance(key, str) or not key.strip():
        return False
    return key.strip().lower() not in PLACEHOLDER_API_KEYS


class TavilyResearchService:
    def __init__(
        self,
        api_key: str | None = None,
        search_depth: Literal["basic", "advanced"] | None = None,
        default_max_results: int | None = None,
        timeout_seconds: float | None = None,
        max_attempts: int = 2,
        client: Any | None = None,
    ) -> None:
        self._api_key = settings.tavily_api_key if api_key is None else api_key
        self.search_depth = (
            settings.tavily_search_depth
            if search_depth is None
            else search_depth
        )
        self.default_max_results = (
            settings.tavily_max_results
            if default_max_results is None
            else default_max_results
        )
        self.timeout_seconds = (
            settings.tavily_timeout_seconds
            if timeout_seconds is None
            else timeout_seconds
        )
        self.max_attempts = max_attempts
        self._client = client
        self._owns_client = client is None

        if self.search_depth not in {"basic", "advanced"}:
            raise ValueError("search_depth must be 'basic' or 'advanced'")
        if not MIN_MAX_RESULTS <= self.default_max_results <= MAX_ALLOWED_RESULTS:
            raise ValueError("default_max_results must be between 1 and 10")
        if not 1 <= self.timeout_seconds <= 120:
            raise ValueError("timeout_seconds must be between 1 and 120")
        if self.max_attempts < 1:
            raise ValueError("max_attempts must be at least 1")

        if client is None and not is_tavily_configured(self._api_key):
            raise TavilyNotConfiguredError("TAVILY_API_KEY is not configured.")

    def _get_client(self) -> Any:
        if self._client is None:
            self._client = TavilyClient(api_key=self._api_key)
        return self._client

    def search(
        self,
        query: str,
        max_results: int | None = None,
    ) -> list[ResearchResult]:
        query = query.strip()
        if not query:
            raise ValueError("query must not be blank")
        if len(query) > MAX_QUERY_LENGTH:
            raise ValueError(f"query must be at most {MAX_QUERY_LENGTH} characters")

        if max_results is None:
            max_results = self.default_max_results
        if not MIN_MAX_RESULTS <= max_results <= MAX_ALLOWED_RESULTS:
            raise ValueError("max_results must be between 1 and 10")

        client = self._get_client()

        try:
            try:
                payload = self._search_with_retries(client, query, max_results)
            except tavily_errors.MissingAPIKeyError as exc:
                raise TavilyNotConfiguredError(
                    "TAVILY_API_KEY is not configured."
                ) from exc
            except tavily_errors.InvalidAPIKeyError as exc:
                raise TavilyAuthenticationError(
                    "Tavily API credentials are invalid."
                ) from exc
            except tavily_errors.UsageLimitExceededError as exc:
                raise TavilyRateLimitError("Tavily rate limit exceeded.") from exc
            except tavily_errors.ForbiddenError as exc:
                raise TavilyAccessDeniedError("Tavily API access was denied.") from exc
            except tavily_errors.BadRequestError as exc:
                raise TavilyBadRequestError(
                    "Tavily rejected the search request."
                ) from exc
            except tavily_errors.TimeoutError as exc:
                raise TavilyTimeoutError("Tavily request timed out.") from exc
            except json.JSONDecodeError as exc:
                raise TavilyResponseError(
                    "Tavily response is not valid JSON."
                ) from exc
            except requests.exceptions.Timeout as exc:
                raise TavilyTimeoutError("Tavily request timed out.") from exc
            except requests.exceptions.ConnectionError as exc:
                raise TavilyNetworkError("Could not reach Tavily.") from exc
            except requests.exceptions.HTTPError as exc:
                status = getattr(exc.response, "status_code", None)
                if status == 429:
                    raise TavilyRateLimitError(
                        "Tavily rate limit exceeded."
                    ) from exc
                if status == 401:
                    raise TavilyAuthenticationError(
                        "Tavily API credentials are invalid."
                    ) from exc
                if status in {403, 432, 433}:
                    raise TavilyAccessDeniedError(
                        "Tavily API access was denied."
                    ) from exc
                raise TavilyAPIError(
                    f"Tavily API request failed with status {status}."
                ) from exc
            except requests.exceptions.RequestException as exc:
                raise TavilyNetworkError("Could not reach Tavily.") from exc

            return self._parse_response(payload)
        finally:
            if self._owns_client:
                self.close()

    def _search_with_retries(
        self,
        client: Any,
        query: str,
        max_results: int,
    ) -> Any:
        for attempt in range(1, self.max_attempts + 1):
            try:
                return client.search(
                    query=query,
                    search_depth=self.search_depth,
                    max_results=max_results,
                    include_raw_content=False,
                    include_answer=False,
                    timeout=self.timeout_seconds,
                )
            except requests.exceptions.HTTPError as exc:
                status = getattr(exc.response, "status_code", None)
                if (
                    status in RETRYABLE_HTTP_STATUSES
                    and attempt < self.max_attempts
                ):
                    logger.warning(
                        "Tavily search attempt %d failed with status %s; retrying.",
                        attempt,
                        status,
                    )
                    continue
                raise
            except requests.exceptions.ConnectionError:
                if attempt < self.max_attempts:
                    logger.warning(
                        "Tavily search attempt %d failed to connect; retrying.",
                        attempt,
                    )
                    continue
                raise

        raise TavilyAPIError("Tavily search attempts were exhausted.")

    def _parse_response(self, payload: Any) -> list[ResearchResult]:
        if not isinstance(payload, dict):
            raise TavilyResponseError("Tavily response is not a JSON object.")

        raw_results = payload.get("results")
        if not isinstance(raw_results, list):
            raise TavilyResponseError("Tavily response has no results list.")

        results: list[ResearchResult] = []
        for raw_result in raw_results:
            if not isinstance(raw_result, dict):
                raise TavilyResponseError("Tavily result is not a JSON object.")
            try:
                results.append(ResearchResult.model_validate(raw_result))
            except ValidationError as exc:
                raise TavilyResponseError(
                    "Tavily result failed validation."
                ) from exc

        return results

    def close(self) -> None:
        if self._client is None:
            return
        close = getattr(self._client, "close", None)
        if callable(close):
            try:
                close()
            except Exception:
                logger.debug("Failed to close the Tavily client.")
        self._client = None


def get_tavily_research_service() -> TavilyResearchService:
    return TavilyResearchService()
