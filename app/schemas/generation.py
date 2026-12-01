from __future__ import annotations

import re

from pydantic import BaseModel, Field, field_validator

from app.core.config import settings

HASHTAG_PATTERN = re.compile(r"^#?[\w]+$", re.UNICODE)


class ContentPackage(BaseModel):
    caption: str = Field(
        min_length=1,
        max_length=settings.caption_max_length,
        description="Final Instagram caption, without hashtags.",
    )
    hashtags: list[str] = Field(
        default_factory=list,
        max_length=settings.hashtag_max_count,
        description="Relevant hashtags, with or without a leading #.",
    )
    image_prompt: str = Field(
        min_length=1,
        max_length=4000,
        description="A detailed prompt for generating the post image.",
    )
    image_alt_text: str = Field(
        min_length=1,
        max_length=1000,
        description="Accessible alt text for the generated image.",
    )
    content_format: str = Field(
        min_length=1,
        max_length=32,
        description="Recommended Instagram format.",
    )

    @field_validator("caption", "image_prompt", "image_alt_text", "content_format")
    @classmethod
    def validate_non_blank(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("field must not be blank")
        return value

    @field_validator("hashtags")
    @classmethod
    def validate_hashtags(cls, value: list[str]) -> list[str]:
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
        if len(cleaned) > settings.hashtag_max_count:
            raise ValueError(
                f"hashtags must contain at most {settings.hashtag_max_count} items"
            )
        return cleaned


class DraftRegenerateRequest(BaseModel):
    regenerate_content: bool = True
    regenerate_image: bool = True
    change_note: str | None = Field(default=None, max_length=1000)
