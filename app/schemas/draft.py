import uuid
from datetime import datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from app.core.config import settings
from app.schemas.generation import HASHTAG_PATTERN


class DraftCreate(BaseModel):
    prompt: str = Field(min_length=1, max_length=5000)

    @field_validator("prompt")
    @classmethod
    def validate_prompt(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("prompt must not be blank")
        return value


class DraftUpdate(BaseModel):
    caption: str | None = Field(
        default=None, max_length=settings.caption_max_length
    )
    hashtags: list[str] | None = Field(
        default=None, max_length=settings.hashtag_max_count
    )
    image_prompt: str | None = Field(default=None, max_length=4000)
    image_alt_text: str | None = Field(default=None, max_length=1000)
    image_url: str | None = Field(default=None, max_length=2048)
    content_format: str | None = Field(default=None, max_length=32)
    change_note: str | None = Field(default=None, max_length=1000)

    @field_validator("caption", "image_prompt", "image_alt_text", "content_format")
    @classmethod
    def validate_optional_non_blank(cls, value: str | None) -> str | None:
        if value is None:
            return None
        value = value.strip()
        return value or None

    @field_validator("hashtags")
    @classmethod
    def validate_hashtags(cls, value: list[str] | None) -> list[str] | None:
        if value is None:
            return None
        cleaned: list[str] = []
        seen: set[str] = set()
        for raw in value:
            tag = raw.strip().replace(" ", "")
            if not tag:
                continue
            if not tag.startswith("#"):
                tag = f"#{tag}"
            if not HASHTAG_PATTERN.match(tag):
                raise ValueError(f"invalid hashtag: {raw!r}")
            normalized = tag.lower()
            if normalized in seen:
                continue
            seen.add(normalized)
            cleaned.append(tag)
        return cleaned

    @model_validator(mode="after")
    def validate_at_least_one_field(self) -> "DraftUpdate":
        if not self.model_fields_set:
            raise ValueError("at least one field must be supplied")
        return self


class DraftApproveRequest(BaseModel):
    expected_content_hash: str | None = Field(default=None, max_length=64)
    actor: str | None = Field(default=None, max_length=255)
    reason: str | None = Field(default=None, max_length=1000)


class DraftRejectRequest(BaseModel):
    reason: str = Field(min_length=1, max_length=1000)
    actor: str | None = Field(default=None, max_length=255)


class DraftRevisionRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    draft_id: uuid.UUID
    revision_number: int
    caption: str | None
    hashtags: list[str] | None
    image_url: str | None
    image_path: str | None
    image_prompt: str | None
    image_alt_text: str | None
    content_format: str | None
    content_hash: str
    source: str
    change_note: str | None
    created_at: datetime


class ApprovalEventRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    draft_id: uuid.UUID
    action: str
    actor: str | None
    reason: str | None
    content_hash: str | None
    event_metadata: dict[str, Any]
    created_at: datetime


class DraftRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    prompt: str
    research_summary: str | None
    research_sources: list[Any]
    content_plan: dict[str, Any] | None
    image_url: str | None
    image_path: str | None
    image_prompt: str | None
    image_alt_text: str | None
    caption: str | None
    hashtags: list[str] | None
    content_format: str | None
    topic: str | None
    thread_id: str | None
    content_hash: str | None
    approved_content_hash: str | None
    approved_at: datetime | None
    approval_metadata: dict[str, Any]
    rejection_reason: str | None
    revision_count: int
    status: str
    created_at: datetime
    updated_at: datetime
