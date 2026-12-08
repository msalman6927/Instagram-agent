from __future__ import annotations

import uuid
from collections.abc import Generator

from fastapi import APIRouter, Depends, Query, Request
from sqlalchemy.orm import Session

from app.core.config import settings
from app.core.security import require_admin_token
from app.database.models import ScheduledPost
from app.database.session import get_db
from app.schemas.publishing import (
    PublishNowRequest,
    PublishResult,
    PublishingAttemptRead,
    ScheduledPostCreate,
    ScheduledPostRead,
    ScheduledPostRetry,
    SchedulerStatus,
)
from app.services.instagram_publisher import (
    PublishingService,
    PublishingValidationError,
)

router = APIRouter(tags=["publishing"])


def get_publishing_service(
    db: Session = Depends(get_db),
) -> Generator[PublishingService, None, None]:
    service = PublishingService(db)
    try:
        yield service
    finally:
        service.close()


@router.post(
    "/api/scheduled-posts",
    response_model=ScheduledPostRead,
    status_code=201,
    dependencies=[Depends(require_admin_token)],
    summary="Schedule an approved draft for future publishing",
)
def schedule_post(
    payload: ScheduledPostCreate,
    service: PublishingService = Depends(get_publishing_service),
) -> ScheduledPost:
    if payload.scheduled_at.tzinfo is None:
        raise PublishingValidationError(
            "scheduled_at must include a timezone offset."
        )
    return service.create_scheduled_post(
        payload.draft_id,
        payload.scheduled_at,
        auto_publish_without_approval=payload.auto_publish_without_approval,
        publishing_mode=payload.publishing_mode,
    )


@router.get(
    "/api/scheduled-posts",
    response_model=list[ScheduledPostRead],
    dependencies=[Depends(require_admin_token)],
)
def list_scheduled_posts(
    service: PublishingService = Depends(get_publishing_service),
) -> list[ScheduledPost]:
    return service.list_scheduled_posts()


@router.get(
    "/api/scheduled-posts/{scheduled_post_id}",
    response_model=ScheduledPostRead,
    dependencies=[Depends(require_admin_token)],
)
def get_scheduled_post(
    scheduled_post_id: uuid.UUID,
    service: PublishingService = Depends(get_publishing_service),
) -> ScheduledPost:
    return service.get_scheduled_post(scheduled_post_id)


@router.get(
    "/api/scheduled-posts/{scheduled_post_id}/attempts",
    response_model=list[PublishingAttemptRead],
    dependencies=[Depends(require_admin_token)],
)
def list_publishing_attempts(
    scheduled_post_id: uuid.UUID,
    service: PublishingService = Depends(get_publishing_service),
) -> list:
    return service.list_attempts(scheduled_post_id)


@router.post(
    "/api/scheduled-posts/{scheduled_post_id}/cancel",
    response_model=ScheduledPostRead,
    dependencies=[Depends(require_admin_token)],
)
def cancel_scheduled_post(
    scheduled_post_id: uuid.UUID,
    reason: str | None = Query(default=None, max_length=1000),
    service: PublishingService = Depends(get_publishing_service),
) -> ScheduledPost:
    return service.cancel_scheduled_post(scheduled_post_id, reason)


@router.post(
    "/api/scheduled-posts/{scheduled_post_id}/retry",
    response_model=ScheduledPostRead,
    dependencies=[Depends(require_admin_token)],
    summary="Re-queue a failed or uncertain post for publishing",
    description=(
        "Only retry an 'uncertain' post after confirming on Instagram that it "
        "was not published, otherwise it may be posted twice."
    ),
)
def retry_scheduled_post(
    scheduled_post_id: uuid.UUID,
    payload: ScheduledPostRetry | None = None,
    service: PublishingService = Depends(get_publishing_service),
) -> ScheduledPost:
    return service.retry_scheduled_post(
        scheduled_post_id,
        payload.scheduled_at if payload else None,
    )


@router.get(
    "/api/scheduler/status",
    response_model=SchedulerStatus,
    dependencies=[Depends(require_admin_token)],
    summary="Inspect the embedded publishing scheduler",
)
def scheduler_status(request: Request) -> SchedulerStatus:
    scheduler = getattr(request.app.state, "scheduler", None)
    if scheduler is None:
        return SchedulerStatus(
            running=False,
            embedded_enabled=settings.scheduler_embedded_enabled,
        )
    return SchedulerStatus(
        embedded_enabled=settings.scheduler_embedded_enabled,
        **scheduler.status(),
    )


@router.post(
    "/api/publish",
    response_model=PublishResult,
    dependencies=[Depends(require_admin_token)],
    summary="Publish an approved draft immediately",
)
def publish_now(
    payload: PublishNowRequest,
    service: PublishingService = Depends(get_publishing_service),
) -> PublishResult:
    outcome = service.publish_now(payload.draft_id)
    return PublishResult(
        scheduled_post_id=outcome.scheduled_post_id,
        publishing_status=outcome.publishing_status,
        media_id=outcome.media_id,
        container_id=outcome.container_id,
        message=outcome.message,
    )
