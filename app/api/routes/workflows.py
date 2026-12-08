from __future__ import annotations

from collections.abc import Callable
from datetime import datetime
from typing import Any
from uuid import UUID

from fastapi import APIRouter, Depends, Request, Response
from fastapi.concurrency import run_in_threadpool
from pydantic import ValidationError
from sqlalchemy.orm import Session

from app.agents.content_workflow import (
    ContentWorkflowRuntime,
    WorkflowStateError,
    WorkflowUnavailableError,
)
from app.core.security import Principal, require_admin_token, require_auth
from app.database.models import ContentDraft, ScheduledPost
from app.database.session import get_db
from app.schemas.publishing import PublishResult, ScheduledPostRead
from app.schemas.workflow import (
    AutoPostRequest,
    AutoPostResponse,
    WorkflowResumeResponse,
    WorkflowResponse,
    WorkflowStartRequest,
)
from app.services.draft_service import DraftDomainError, approve_draft
from app.services.instagram_publisher import (
    PublishingError,
    PublishingService,
    PublishOutcome,
)

router = APIRouter(
    prefix="/api/workflows",
    tags=["workflows"],
    dependencies=[Depends(require_auth)],
)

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


def _approve_and_dispatch(
    db: Session,
    draft_id: UUID,
    scheduled_at: datetime | None,
    service_factory: Callable[[Session], PublishingService],
    actor: str = "auto-post",
) -> tuple[str, ScheduledPost | None, PublishOutcome | None]:
    draft = db.get(ContentDraft, draft_id)
    if draft is None:
        raise WorkflowStateError()
    approve_draft(
        draft,
        actor=actor,
        reason="Auto-approved from prompt via /api/workflows/auto-post.",
    )
    db.commit()
    db.refresh(draft)

    service = service_factory(db)
    try:
        if scheduled_at is not None:
            scheduled_post = service.create_scheduled_post(
                draft.id,
                scheduled_at,
                auto_publish_without_approval=True,
            )
            return "scheduled", scheduled_post, None
        outcome = service.publish_now(draft.id, worker_id="auto-post")
        return "published", None, outcome
    finally:
        service.close()


def get_auto_post_service_factory() -> Callable[[Session], PublishingService]:
    return lambda db: PublishingService(db)


@router.post(
    "/auto-post",
    response_model=AutoPostResponse,
    dependencies=[Depends(require_admin_token)],
    summary="Prompt to Instagram: generate, auto-approve, then publish or schedule",
    description=(
        "Runs the full content workflow for the prompt, auto-approves the "
        "resulting draft, then publishes it immediately or schedules it for "
        "`scheduled_at`. Requires `confirm: true`."
    ),
)
async def auto_post(
    request: AutoPostRequest,
    response: Response,
    runtime: ContentWorkflowRuntime = Depends(get_workflow_runtime),
    db: Session = Depends(get_db),
    service_factory: Callable[[Session], PublishingService] = Depends(
        get_auto_post_service_factory
    ),
    principal: Principal = Depends(require_auth),
) -> AutoPostResponse:
    values = await runtime.start_generation_workflow(
        request.prompt,
        request.thread_id,
    )
    workflow = _workflow_response(values)
    if workflow.workflow_status != "completed" or workflow.draft_id is None:
        response.status_code = _workflow_http_status(values)
        if response.status_code == 200:
            response.status_code = 502
        return AutoPostResponse(
            workflow=workflow,
            draft_id=workflow.draft_id,
            error_message=workflow.error_message
            or "Content workflow did not complete.",
        )

    try:
        action, scheduled_post, outcome = await run_in_threadpool(
            _approve_and_dispatch,
            db,
            workflow.draft_id,
            request.scheduled_at,
            service_factory,
            f"auto-post:{principal.actor}",
        )
    except (PublishingError, DraftDomainError) as exc:
        db.rollback()
        response.status_code = exc.http_status
        detail = str(exc).strip()
        message = exc.public_message
        if detail and detail != message:
            message = f"{message} {detail}"
        return AutoPostResponse(
            workflow=workflow,
            draft_id=workflow.draft_id,
            error_message=message,
        )

    return AutoPostResponse(
        workflow=workflow,
        draft_id=workflow.draft_id,
        action=action,
        scheduled_post=(
            ScheduledPostRead.model_validate(scheduled_post)
            if scheduled_post is not None
            else None
        ),
        publish_result=(
            PublishResult(
                scheduled_post_id=outcome.scheduled_post_id,
                publishing_status=outcome.publishing_status,
                media_id=outcome.media_id,
                container_id=outcome.container_id,
                message=outcome.message,
            )
            if outcome is not None
            else None
        ),
    )
