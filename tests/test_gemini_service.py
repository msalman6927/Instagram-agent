import json

import httpx
import pytest
from google.genai import errors

from app.schemas.content_plan import ContentPlan
from app.schemas.generation import ContentPackage
from app.services.gemini import (
    GeminiAPIError,
    GeminiNotConfiguredError,
    GeminiRateLimitError,
    GeminiResponseError,
    GeminiService,
    GeminiTimeoutError,
    is_gemini_configured,
)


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


class FakeResponse:
    def __init__(self, text: str | None) -> None:
        self.text = text


class FakeModels:
    def __init__(self, response: FakeResponse | None = None, error=None) -> None:
        self.response = response
        self.error = error
        self.last_call: dict | None = None

    def generate_content(self, **kwargs):
        self.last_call = kwargs
        if self.error is not None:
            raise self.error
        return self.response


class FakeClient:
    def __init__(self, response: FakeResponse | None = None, error=None) -> None:
        self.models = FakeModels(response=response, error=error)
        self.closed = False

    def close(self) -> None:
        self.closed = True


def build_service(response: FakeResponse | None = None, error=None) -> GeminiService:
    return GeminiService(
        api_key="test-key",
        model="gemini-test-model",
        timeout_seconds=5,
        client=FakeClient(response=response, error=error),
    )


def test_gemini_service_requires_api_key() -> None:
    with pytest.raises(GeminiNotConfiguredError):
        GeminiService(api_key="")


def test_gemini_service_rejects_placeholder_api_key() -> None:
    with pytest.raises(GeminiNotConfiguredError):
        GeminiService(api_key="your_gemini_api_key_here")


def test_is_gemini_configured() -> None:
    assert is_gemini_configured("real-looking-key")
    assert not is_gemini_configured(None)
    assert not is_gemini_configured("")
    assert not is_gemini_configured("your_gemini_api_key_here")


def test_generate_content_plan_success() -> None:
    service = build_service(
        response=FakeResponse(json.dumps(valid_plan_payload()))
    )

    plan = service.generate_content_plan("AI tools for students")

    assert isinstance(plan, ContentPlan)
    assert plan.topic == "AI tools for students"
    assert len(plan.key_points) == 3

    call = service._client.models.last_call
    assert call is not None
    assert call["model"] == "gemini-test-model"
    assert call["contents"] == "AI tools for students"
    config = call["config"]
    assert config.response_mime_type == "application/json"
    assert config.response_json_schema == ContentPlan.model_json_schema()
    assert config.system_instruction


def test_generate_content_plan_rejects_invalid_json() -> None:
    service = build_service(response=FakeResponse("not-json"))

    with pytest.raises(GeminiResponseError):
        service.generate_content_plan("AI tools for students")


def test_generate_content_plan_rejects_missing_fields() -> None:
    service = build_service(response=FakeResponse('{"topic": "AI"}'))

    with pytest.raises(GeminiResponseError):
        service.generate_content_plan("AI tools for students")


def test_generate_content_plan_rejects_unexpected_fields() -> None:
    payload = valid_plan_payload()
    payload["unexpected"] = "value"
    service = build_service(response=FakeResponse(json.dumps(payload)))

    with pytest.raises(GeminiResponseError):
        service.generate_content_plan("AI tools for students")


def test_generate_content_plan_rejects_invalid_key_points() -> None:
    payload = valid_plan_payload()
    payload["key_points"] = ["one", "two"]
    service = build_service(response=FakeResponse(json.dumps(payload)))

    with pytest.raises(GeminiResponseError):
        service.generate_content_plan("AI tools for students")


def test_generate_content_plan_rejects_empty_response() -> None:
    service = build_service(response=FakeResponse(None))

    with pytest.raises(GeminiResponseError):
        service.generate_content_plan("AI tools for students")


def test_generate_content_plan_handles_rate_limit() -> None:
    service = build_service(
        error=errors.ClientError(429, {"error": {"message": "quota"}})
    )

    with pytest.raises(GeminiRateLimitError):
        service.generate_content_plan("AI tools for students")


def test_generate_content_plan_handles_api_error() -> None:
    service = build_service(
        error=errors.ServerError(500, {"error": {"message": "internal"}})
    )

    with pytest.raises(GeminiAPIError):
        service.generate_content_plan("AI tools for students")


def test_generate_content_plan_handles_api_timeout_status() -> None:
    service = build_service(
        error=errors.ServerError(504, {"error": {"message": "timeout"}})
    )

    with pytest.raises(GeminiTimeoutError):
        service.generate_content_plan("AI tools for students")


def test_generate_content_plan_handles_transport_timeout() -> None:
    service = build_service(error=httpx.ReadTimeout("timed out"))

    with pytest.raises(GeminiTimeoutError):
        service.generate_content_plan("AI tools for students")


def test_generate_content_plan_closes_owned_client(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_client = FakeClient(
        response=FakeResponse(json.dumps(valid_plan_payload()))
    )
    monkeypatch.setattr(
        "app.services.gemini.genai.Client",
        lambda **kwargs: fake_client,
    )
    service = GeminiService(api_key="test-key")

    service.generate_content_plan("AI tools for students")

    assert fake_client.closed is True
    assert service._client is None


def valid_package_payload() -> dict:
    return {
        "caption": "Five AI tools that help students study smarter.",
        "hashtags": ["#AI", "#Students"],
        "image_prompt": "Students using AI tools in a bright library.",
        "image_alt_text": "Students studying with laptops in a library.",
        "content_format": "single_image",
    }


def test_generate_content_package_success() -> None:
    service = build_service(
        response=FakeResponse(json.dumps(valid_package_payload()))
    )

    package = service.generate_content_package(
        "AI tools for students",
        valid_plan_payload(),
        [{"title": "Source", "url": "https://example.com", "content": "Text"}],
    )

    assert isinstance(package, ContentPackage)
    assert package.caption == valid_package_payload()["caption"]
    assert package.hashtags == ["#AI", "#Students"]
    call = service._client.models.last_call
    assert "AI tools for students" in call["contents"]
    assert "Source" in call["contents"]
    assert call["config"].response_json_schema == (
        ContentPackage.model_json_schema()
    )


def test_generate_content_package_rejects_invalid_response() -> None:
    service = build_service(response=FakeResponse("{}"))

    with pytest.raises(GeminiResponseError):
        service.generate_content_package(
            "AI tools for students",
            valid_plan_payload(),
        )


def test_revise_content_package_success() -> None:
    revised = valid_package_payload()
    revised["caption"] = "An improved caption."
    service = build_service(response=FakeResponse(json.dumps(revised)))

    package = service.revise_content_package(
        "AI tools for students",
        valid_plan_payload(),
        valid_package_payload(),
        "Make the caption more direct.",
    )

    assert package.caption == "An improved caption."
    call = service._client.models.last_call
    assert "Make the caption more direct." in call["contents"]
    assert "Current content" in call["contents"]
