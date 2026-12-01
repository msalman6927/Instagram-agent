import pytest
from pydantic import ValidationError

from app.schemas.content_plan import ContentPlan, ContentPlanRequest


def valid_plan_payload() -> dict:
    return {
        "topic": "AI tools for students",
        "target_audience": "University students",
        "content_angle": "Useful AI tools for academic productivity",
        "content_type": "single_image",
        "visual_concept": "Modern educational technology design",
        "key_points": [
            "Research assistance",
            "Writing assistance",
            "Productivity",
        ],
        "suggested_caption_direction": "Educational and engaging",
        "suggested_tone": "Professional",
    }


def test_content_plan_request_trims_prompt() -> None:
    request = ContentPlanRequest(prompt="   AI tools for students   ")

    assert request.prompt == "AI tools for students"


def test_content_plan_request_rejects_blank_prompt() -> None:
    with pytest.raises(ValidationError):
        ContentPlanRequest(prompt="   ")


def test_content_plan_accepts_valid_payload() -> None:
    plan = ContentPlan.model_validate(valid_plan_payload())

    assert plan.topic == "AI tools for students"
    assert len(plan.key_points) == 3


def test_content_plan_rejects_missing_fields() -> None:
    payload = valid_plan_payload()
    del payload["visual_concept"]

    with pytest.raises(ValidationError):
        ContentPlan.model_validate(payload)


def test_content_plan_rejects_blank_string_fields() -> None:
    payload = valid_plan_payload()
    payload["topic"] = "   "

    with pytest.raises(ValidationError):
        ContentPlan.model_validate(payload)


def test_content_plan_rejects_too_few_key_points() -> None:
    payload = valid_plan_payload()
    payload["key_points"] = ["Only one point"]

    with pytest.raises(ValidationError):
        ContentPlan.model_validate(payload)


def test_content_plan_rejects_blank_key_points() -> None:
    payload = valid_plan_payload()
    payload["key_points"] = ["One", "  ", "Three"]

    with pytest.raises(ValidationError):
        ContentPlan.model_validate(payload)
