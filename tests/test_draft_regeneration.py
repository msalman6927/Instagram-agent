from __future__ import annotations

from fastapi.testclient import TestClient
from sqlalchemy.orm import Session

from app.database.models import ContentDraft
from app.schemas.content_plan import ContentPlan
from app.schemas.generation import ContentPackage
from app.services.draft_service import approve_draft
from app.services.gemini_image import GeneratedImage
from app.services.storage import StoredImage


def plan_payload() -> dict:
    return ContentPlan(
        topic="AI study tools",
        target_audience="Students",
        content_angle="Practical tools",
        content_type="single_image",
        visual_concept="A bright study desk",
        key_points=["Tool one", "Tool two", "Tool three"],
        suggested_caption_direction="Helpful",
        suggested_tone="Friendly",
    ).model_dump(mode="json")


class StubGemini:
    def __init__(self) -> None:
        self.calls = 0

    def generate_content_package(self, *args, **kwargs) -> ContentPackage:
        self.calls += 1
        return ContentPackage(
            caption="A freshly regenerated caption.",
            hashtags=["#AI", "#Study"],
            image_prompt="A bright modern study desk with a laptop.",
            image_alt_text="A laptop on a bright study desk.",
            content_format="single_image",
        )

    def close(self) -> None:
        pass


class StubImage:
    def generate_image(self, prompt: str) -> GeneratedImage:
        return GeneratedImage(
            image_bytes=b"new-image",
            mime_type="image/png",
            model="test",
            prompt=prompt,
        )

    def close(self) -> None:
        pass


class StubStorage:
    def save_image(self, draft_id, image_bytes, mime_type) -> StoredImage:
        return StoredImage(
            path=f"media/{draft_id}/new.png",
            public_url=f"https://cdn.example.com/{draft_id}/new.png",
            mime_type=mime_type,
            size_bytes=len(image_bytes),
        )


def test_regenerate_invalidates_existing_approval(
    client: TestClient,
    db_session: Session,
    admin_headers: dict[str, str],
    monkeypatch,
) -> None:
    draft = ContentDraft(
        prompt="Create a post about AI study tools.",
        research_sources=[],
        content_plan=plan_payload(),
        caption="Old caption.",
        hashtags=["#Old"],
        image_url="https://cdn.example.com/old.png",
        image_path="media/old.png",
        image_prompt="Old prompt.",
        image_alt_text="Old alt text.",
        content_format="single_image",
        status="draft",
        approval_metadata={},
    )
    db_session.add(draft)
    db_session.flush()
    approve_draft(draft, actor="tester")
    db_session.commit()
    db_session.refresh(draft)

    monkeypatch.setattr(
        "app.api.routes.drafts.get_gemini_service",
        lambda: StubGemini(),
    )
    monkeypatch.setattr(
        "app.api.routes.drafts.get_gemini_image_service",
        lambda: StubImage(),
    )
    monkeypatch.setattr(
        "app.api.routes.drafts.get_storage_service",
        lambda: StubStorage(),
    )

    response = client.post(
        f"/api/drafts/{draft.id}/regenerate",
        json={
            "regenerate_content": True,
            "regenerate_image": True,
            "change_note": "Make it fresher.",
        },
        headers=admin_headers,
    )

    assert response.status_code == 200
    body = response.json()
    assert body["caption"] == "A freshly regenerated caption."
    assert body["status"] == "pending_approval"
    assert body["approved_content_hash"] is None
    assert body["image_url"] == (
        f"https://cdn.example.com/{draft.id}/new.png"
    )
    assert body["revision_count"] == 1

    events = client.get(
        f"/api/drafts/{draft.id}/approval-events",
        headers=admin_headers,
    ).json()
    assert events[-1]["action"] == "approval_revoked"
