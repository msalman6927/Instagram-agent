from __future__ import annotations

from collections.abc import Mapping
from typing import Any
from uuid import UUID

from pydantic import BaseModel, Field, field_validator

from app.agents.state import WorkflowStatus
from app.schemas.content_plan import ContentPlan
from app.schemas.generation import ContentPackage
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
