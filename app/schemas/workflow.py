from __future__ import annotations

from collections.abc import Mapping
from datetime import datetime, timezone
from typing import Any, Literal
from uuid import UUID

from pydantic import BaseModel, Field, field_validator, model_validator

from app.agents.state import WorkflowStatus
from app.schemas.content_plan import ContentPlan
from app.schemas.generation import ContentPackage
from app.schemas.publishing import PublishResult, ScheduledPostRead
from app.schemas.research import ResearchResult


class WorkflowStartRequest(BaseModel):
    prompt: str = Field(min_length=1, max_length=5000)
    thread_id: UUID | None = None

    @field_validator("prompt")
    @classmethod
    def validate_prompt(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("prompt must not be blank")
        return value


class WorkflowResponse(BaseModel):
    thread_id: UUID
    workflow_status: WorkflowStatus
    user_prompt: str
    research_query: str
    research_results: list[ResearchResult]
    content_plan: ContentPlan | None = None
    generated_content: ContentPackage | None = None
    image_url: str | None = None
    image_path: str | None = None
    draft_id: UUID | None = None
    content_hash: str | None = None
    current_step: str
    error_message: str | None = None
    error_code: str | None = None

    @classmethod
    def from_state(cls, values: Mapping[str, Any]) -> "WorkflowResponse":
        return cls(
            thread_id=values["thread_id"],
            workflow_status=values["workflow_status"],
            user_prompt=values["user_prompt"],
            research_query=values["research_query"],
            research_results=values.get("research_results") or [],
            content_plan=values.get("content_plan"),
            generated_content=values.get("generated_content"),
            image_url=values.get("image_url"),
            image_path=values.get("image_path"),
            draft_id=values.get("draft_id"),
            content_hash=values.get("content_hash"),
            current_step=values["current_step"],
            error_message=values.get("error_message"),
            error_code=values.get("error_code"),
        )


class WorkflowResumeResponse(WorkflowResponse):
    resumed: bool
    message: str | None = None


class AutoPostRequest(WorkflowStartRequest):
    """Generate a post from a prompt, auto-approve it, then publish or schedule."""

    scheduled_at: datetime | None = Field(
        default=None,
        description=(
            "Timezone-aware future time to schedule the post. "
            "Omit to publish immediately."
        ),
    )
    confirm: bool = Field(
        default=False,
        description=(
            "Must be true. The generated post is auto-approved and published "
            "to Instagram without manual review."
        ),
    )

    @model_validator(mode="after")
    def validate_auto_post(self) -> "AutoPostRequest":
        if self.confirm is not True:
            raise ValueError("confirm must be true to auto-post")
        if self.scheduled_at is not None:
            if (
                self.scheduled_at.tzinfo is None
                or self.scheduled_at.utcoffset() is None
            ):
                raise ValueError("scheduled_at must include a timezone offset")
            if self.scheduled_at <= datetime.now(timezone.utc):
                raise ValueError("scheduled_at must be in the future")
        return self


class AutoPostResponse(BaseModel):
    workflow: WorkflowResponse
    draft_id: UUID | None = None
    action: Literal["published", "scheduled", "none"] = "none"
    scheduled_post: ScheduledPostRead | None = None
    publish_result: PublishResult | None = None
    error_message: str | None = None
