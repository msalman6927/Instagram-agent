from pydantic import BaseModel, Field, field_validator


class ContentPlanRequest(BaseModel):
    prompt: str = Field(min_length=1, max_length=5000)

    @field_validator("prompt")
    @classmethod
    def validate_prompt(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("prompt must not be blank")
        return value


class ContentPlan(BaseModel):
    topic: str = Field(description="Short, specific topic of the Instagram post.")
    target_audience: str = Field(
        description="The audience the post is primarily written for."
    )
    content_angle: str = Field(
        description="The specific angle or perspective used to present the topic."
    )
    content_type: str = Field(
        description=(
            "Recommended Instagram format, such as single_image, carousel, "
            "reel, or story."
        )
    )
    visual_concept: str = Field(
        description="A concrete visual direction for the post image or images."
    )
    key_points: list[str] = Field(
        description="Three to seven distinct points the post should communicate."
    )
    suggested_caption_direction: str = Field(
        description="Guidance for the later caption-writing step."
    )
    suggested_tone: str = Field(
        description="The tone the caption and visuals should use."
    )

    @field_validator(
        "topic",
        "target_audience",
        "content_angle",
        "content_type",
        "visual_concept",
        "suggested_caption_direction",
        "suggested_tone",
    )
    @classmethod
    def validate_non_blank(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("field must not be blank")
        return value

    @field_validator("key_points")
    @classmethod
    def validate_key_points(cls, value: list[str]) -> list[str]:
        cleaned = [point.strip() for point in value]
        if not 3 <= len(cleaned) <= 10:
            raise ValueError("key_points must contain between 3 and 10 points")
        if any(not point for point in cleaned):
            raise ValueError("key_points must not contain blank entries")
        return cleaned
