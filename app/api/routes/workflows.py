from __future__ import annotations

from typing import Any
from uuid import UUID

from fastapi import APIRouter, Depends, Request, Response
from pydantic import ValidationError

from app.agents.content_workflow import (
    ContentWorkflowRuntime,
    WorkflowStateError,
    WorkflowUnavailableError,
)
from app.schemas.workflow import (
    WorkflowResumeResponse,
    WorkflowResponse,
    WorkflowStartRequest,
)

router = APIRouter(prefix="/api/workflows", tags=["workflows"])

FAILURE_HTTP_STATUS = {
    "tavily_not_configured": 503,
    "gemini_not_configured": 503,
    "gemini_image_not_configured": 503,
    "tavily_rate_limit": 429,
    "gemini_rate_limit": 429,
    "gemini_image_rate_limit": 429,
    "tavily_timeout": 504,
    "gemini_timeout": 504,
    "gemini_image_timeout": 504,
    "storage_error": 500,
    "draft_save_error": 500,
}


def get_workflow_runtime(request: Request) -> ContentWorkflowRuntime:
    runtime = getattr(request.app.state, "workflow_runtime", None)
    if not isinstance(runtime, ContentWorkflowRuntime):
        raise WorkflowUnavailableError()
    return runtime


def _workflow_http_status(values: dict[str, Any]) -> int:
    status = values.get("workflow_status")
    if status in {
        "research_failed",
        "planning_failed",
        "generation_failed",
        "image_failed",
        "draft_save_failed",
    }:
        return FAILURE_HTTP_STATUS.get(values.get("error_code") or "", 502)
    return 200


def _workflow_response(values: dict[str, Any]) -> WorkflowResponse:
    try:
        return WorkflowResponse.from_state(values)
    except (KeyError, TypeError, ValidationError) as exc:
        raise WorkflowStateError() from exc


@router.post(
    "/content-plan",
    response_model=WorkflowResponse,
    summary="Run the research-to-content-plan LangGraph workflow",
)
async def start_content_workflow(
    request: WorkflowStartRequest,
    response: Response,
    runtime: ContentWorkflowRuntime = Depends(get_workflow_runtime),
) -> WorkflowResponse:
    values = await runtime.start_workflow(request.prompt, request.thread_id)
    response.status_code = _workflow_http_status(values)
    return _workflow_response(values)


@router.post(
    "/content",
    response_model=WorkflowResponse,
    summary="Run the full research-to-image-to-draft LangGraph workflow",
)
async def start_full_content_workflow(
    request: WorkflowStartRequest,
    response: Response,
    runtime: ContentWorkflowRuntime = Depends(get_workflow_runtime),
) -> WorkflowResponse:
    values = await runtime.start_generation_workflow(
        request.prompt,
        request.thread_id,
    )
    response.status_code = _workflow_http_status(values)
    return _workflow_response(values)


@router.get(
    "/{thread_id}",
    response_model=WorkflowResponse,
    summary="Retrieve a persisted workflow by thread ID",
)
async def get_content_workflow(
    thread_id: UUID,
    runtime: ContentWorkflowRuntime = Depends(get_workflow_runtime),
) -> WorkflowResponse:
    values = await runtime.get_workflow(thread_id)
    return _workflow_response(values)


@router.post(
    "/{thread_id}/resume",
    response_model=WorkflowResumeResponse,
    summary="Resume a persisted workflow from its latest checkpoint",
)
async def resume_content_workflow(
    thread_id: UUID,
    response: Response,
    runtime: ContentWorkflowRuntime = Depends(get_workflow_runtime),
) -> WorkflowResumeResponse:
    values, resumed, message = await runtime.resume_workflow(thread_id)
    response.status_code = _workflow_http_status(values)
    base = _workflow_response(values)
    return WorkflowResumeResponse(
        **base.model_dump(),
        resumed=resumed,
        message=message,
    )
