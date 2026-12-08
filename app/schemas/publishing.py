from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class ScheduledPostCreate(BaseModel):
    draft_id: uuid.UUID
    scheduled_at: datetime
    publishing_mode: Literal["scheduled"] = "scheduled"
    auto_publish_without_approval: bool = False

    @model_validator(mode="after")
    def validate_auto_publish(self) -> "ScheduledPostCreate":
        return self


class PublishNowRequest(BaseModel):
    draft_id: uuid.UUID
    confirm: bool = Field(
        default=False,
        description="Must be true. Publishing an approved draft is irreversible.",
    )

    @model_validator(mode="after")
    def validate_confirmation(self) -> "PublishNowRequest":
        if self.confirm is not True:
            raise ValueError("confirm must be true to publish")
        return self


class ScheduledPostRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    draft_id: uuid.UUID
    account_id: uuid.UUID | None
    publishing_mode: str
    scheduled_at: datetime | None
    approval_deadline: datetime | None
    auto_publish_without_approval: bool
    approval_status: str
    publishing_status: str
    content_hash: str | None
    idempotency_key: str | None
    attempt_count: int
    max_attempts: int
    last_error: str | None
    cancel_reason: str | None
    started_at: datetime | None
    completed_at: datetime | None
    created_at: datetime
    updated_at: datetime


class PublishingAttemptRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    scheduled_post_id: uuid.UUID
    attempt_number: int
    status: str
    idempotency_key: str | None
    container_id: str | None
    media_id: str | None
    error_code: str | None
    error_message: str | None
    response_metadata: dict[str, Any]
    started_at: datetime
    finished_at: datetime | None


class ScheduledPostRetry(BaseModel):
    scheduled_at: datetime | None = Field(
        default=None,
        description="Optional new timezone-aware time. Defaults to now.",
    )


class SchedulerStatus(BaseModel):
    running: bool
    embedded_enabled: bool
    worker_id: str | None = None
    poll_interval_seconds: float | None = None
    started_at: datetime | None = None
    last_cycle_at: datetime | None = None
    cycles: int = 0
    last_result: dict[str, Any] | None = None
    last_error: str | None = None


class PublishResult(BaseModel):
    scheduled_post_id: uuid.UUID
    publishing_status: str
    media_id: str | None = None
    container_id: str | None = None
    message: str | None = None
