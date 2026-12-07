from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable
from typing import Any

from pydantic import ValidationError

from app.agents.state import ContentWorkflowState
from app.schemas.content_plan import ContentPlan
from app.schemas.research import ResearchResult
from app.services.gemini import (
    GeminiNotConfiguredError,
    GeminiRateLimitError,
    GeminiResponseError,
    GeminiService,
    GeminiServiceError,
    GeminiTimeoutError,
)
from app.services.tavily_research import (
    TavilyAccessDeniedError,
    TavilyAuthenticationError,
    TavilyBadRequestError,
    TavilyNetworkError,
    TavilyNotConfiguredError,
    TavilyRateLimitError,
    TavilyResearchError,
    TavilyResearchService,
    TavilyResponseError,
    TavilyTimeoutError,
)

logger = logging.getLogger(__name__)

ResearchServiceFactory = Callable[[], TavilyResearchService]
PlanningServiceFactory = Callable[[], GeminiService]

MAX_SOURCE_TITLE_LENGTH = 300
MAX_SOURCE_CONTENT_LENGTH = 1200


def _research_error_code(exc: TavilyResearchError) -> str:
    if isinstance(exc, TavilyNotConfiguredError):
        return "tavily_not_configured"
    if isinstance(exc, TavilyAuthenticationError):
        return "tavily_authentication"
    if isinstance(exc, TavilyAccessDeniedError):
        return "tavily_access_denied"
    if isinstance(exc, TavilyBadRequestError):
        return "tavily_bad_request"
    if isinstance(exc, TavilyRateLimitError):
        return "tavily_rate_limit"
    if isinstance(exc, TavilyTimeoutError):
        return "tavily_timeout"
    if isinstance(exc, TavilyNetworkError):
        return "tavily_network"
    if isinstance(exc, TavilyResponseError):
        return "tavily_response"
    return "tavily_error"


def _planning_error_code(exc: GeminiServiceError) -> str:
    if isinstance(exc, GeminiNotConfiguredError):
        return "gemini_not_configured"
    if isinstance(exc, GeminiRateLimitError):
        return "gemini_rate_limit"
    if isinstance(exc, GeminiTimeoutError):
        return "gemini_timeout"
    if isinstance(exc, GeminiResponseError):
        return "gemini_response"
    return "gemini_error"


def _close_service(service: Any | None) -> None:
    if service is None:
        return
    close = getattr(service, "close", None)
    if callable(close):
        try:
            close()
        except Exception:
            logger.debug("Failed to close a workflow service client.")


def _research_failure(
    message: str,
    error_code: str,
) -> ContentWorkflowState:
    return ContentWorkflowState(
        current_step="research_failed",
        workflow_status="research_failed",
        error_message=message,
        error_code=error_code,
    )


def _planning_failure(
    message: str,
    error_code: str,
) -> ContentWorkflowState:
    return ContentWorkflowState(
        current_step="planning_failed",
        workflow_status="planning_failed",
        error_message=message,
        error_code=error_code,
    )


def _validate_research_results(results: Any) -> list[ResearchResult]:
    if not isinstance(results, list):
        raise TavilyResponseError("Tavily response has no results list.")

    validated: list[ResearchResult] = []
    for result in results:
        if isinstance(result, ResearchResult):
            validated.append(result)
        else:
            validated.append(ResearchResult.model_validate(result))
    return validated


def _truncate(value: Any, limit: int) -> str:
    text = "" if value is None else str(value).strip()
    if len(text) <= limit:
        return text
    return f"{text[:limit].rstrip()}..."


def build_content_planning_prompt(
    user_prompt: str,
    research_results: list[dict[str, Any]],
) -> str:
    source_blocks = []
    for index, result in enumerate(research_results, start=1):
        title = _truncate(result.get("title"), MAX_SOURCE_TITLE_LENGTH)
        url = _truncate(result.get("url"), 2048)
        content = _truncate(result.get("content"), MAX_SOURCE_CONTENT_LENGTH)
        published_date = result.get("published_date")
        published_line = (
            f"Published: {_truncate(published_date, 100)}\n"
            if published_date
            else ""
        )
        source_blocks.append(
            f"[{index}] {title}\n"
            f"URL: {url}\n"
            f"{published_line}"
            f"Content: {content}"
        )

    sources = "\n\n".join(source_blocks)
    return (
        "Create a structured Instagram content plan for the original request "
        "using the research findings below.\n\n"
        f"Original request:\n{user_prompt}\n\n"
        f"Research findings:\n{sources}\n\n"
        "Requirements:\n"
        "- Base the plan on the research findings above.\n"
        "- Do not invent sources, statistics, quotes, or claims that are not "
        "present in the findings.\n"
        "- If the findings are insufficient, keep the plan general instead of "
        "filling gaps with unsupported facts.\n"
        "- Do not write the final caption or hashtags."
    )


def make_research_node(
    service_factory: ResearchServiceFactory,
) -> Callable[[ContentWorkflowState], Any]:
    async def research_node(state: ContentWorkflowState) -> ContentWorkflowState:
        query = (state.get("research_query") or "").strip()
        if not query:
            return _research_failure(
                "The workflow prompt could not be used for research.",
                "invalid_research_query",
            )

        service: Any | None = None
        try:
            service = service_factory()
            results = await asyncio.to_thread(service.search, query)
            validated_results = _validate_research_results(results)
        except TavilyResearchError as exc:
            logger.error("Workflow research failed: %s", type(exc).__name__)
            return _research_failure(
                exc.public_message,
                _research_error_code(exc),
            )
        except ValidationError:
            return _research_failure(
                "Tavily returned an invalid search response.",
                "tavily_response",
            )
        except ValueError:
            return _research_failure(
                "The workflow prompt could not be used for research.",
                "invalid_research_query",
            )
        except Exception as exc:
            logger.error(
                "Unexpected workflow research failure: %s",
                type(exc).__name__,
            )
            return _research_failure(
                "Web research failed unexpectedly.",
                "research_error",
            )
        finally:
            _close_service(service)

        serialized_results = [
            result.model_dump(mode="json") for result in validated_results
        ]
        if not serialized_results:
            return ContentWorkflowState(
                research_results=[],
                content_plan=None,
                current_step="no_research_results",
                workflow_status="no_research_results",
                error_message="No relevant research results were found.",
                error_code=None,
            )

        return ContentWorkflowState(
            research_results=serialized_results,
            content_plan=None,
            current_step="research_complete",
            workflow_status="research_completed",
            error_message=None,
            error_code=None,
        )

    return research_node


def make_content_planning_node(
    service_factory: PlanningServiceFactory,
    *,
    completion_status: str = "completed",
    completion_step: str = "completed",
) -> Callable[[ContentWorkflowState], Any]:
    async def content_planning_node(
        state: ContentWorkflowState,
    ) -> ContentWorkflowState:
        user_prompt = (state.get("user_prompt") or "").strip()
        research_results = state.get("research_results") or []

        if not user_prompt or not research_results:
            return _planning_failure(
                "Workflow state is incomplete.",
                "invalid_workflow_state",
            )

        try:
            validated_results = [
                ResearchResult.model_validate(result)
                for result in research_results
            ]
        except ValidationError:
            return _planning_failure(
                "Workflow research state is invalid.",
                "invalid_workflow_state",
            )

        prompt = build_content_planning_prompt(
            user_prompt,
            [result.model_dump(mode="json") for result in validated_results],
        )

        service: Any | None = None
        try:
            service = service_factory()
            plan = await asyncio.to_thread(service.generate_content_plan, prompt)
            validated_plan = (
                plan
                if isinstance(plan, ContentPlan)
                else ContentPlan.model_validate(plan)
            )
            plan_data = validated_plan.model_dump(mode="json")
        except GeminiServiceError as exc:
            logger.error("Workflow content planning failed: %s", type(exc).__name__)
            return _planning_failure(
                exc.public_message,
                _planning_error_code(exc),
            )
        except ValidationError:
            return _planning_failure(
                "Gemini returned an invalid content plan.",
                "gemini_response",
            )
        except ValueError:
            return _planning_failure(
                "The workflow prompt could not be used for content planning.",
                "invalid_planning_prompt",
            )
        except Exception as exc:
            logger.error(
                "Unexpected workflow content planning failure: %s",
                type(exc).__name__,
            )
            return _planning_failure(
                "Content planning failed unexpectedly.",
                "planning_error",
            )
        finally:
            _close_service(service)

        return ContentWorkflowState(
            content_plan=plan_data,
            current_step=completion_step,
            workflow_status=completion_status,
            error_message=None,
            error_code=None,
        )

    return content_planning_node
