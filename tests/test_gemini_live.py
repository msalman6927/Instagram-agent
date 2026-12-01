import pytest

from app.services.gemini import GeminiService, is_gemini_configured


@pytest.mark.live
@pytest.mark.skipif(
    not is_gemini_configured(),
    reason="GEMINI_API_KEY is not configured with a real key",
)
def test_live_gemini_content_plan_generation() -> None:
    service = GeminiService()

    plan = service.generate_content_plan(
        "Create an Instagram post about 5 AI tools students should know in 2026."
    )

    assert plan.topic
    assert plan.target_audience
    assert plan.visual_concept
    assert 3 <= len(plan.key_points) <= 10
