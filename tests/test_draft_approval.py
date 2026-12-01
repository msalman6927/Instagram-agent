from __future__ import annotations

from fastapi.testclient import TestClient
from sqlalchemy.orm import Session

from app.core.config import settings
from app.database.models import ContentDraft
from app.services.draft_service import approve_draft


def make_draft(db: Session) -> ContentDraft:
    draft = ContentDraft(
        prompt="Create a post about AI study tools.",
        research_sources=[],
        caption="Five AI tools that help students study smarter.",
        hashtags=["#AI", "#Students"],
        image_url="https://cdn.example.com/image.png",
        image_path="media/image.png",
        image_prompt="Students using AI tools.",
        image_alt_text="Students studying with AI tools.",
        content_format="single_image",
        status="draft",
        approval_metadata={},
    )
    db.add(draft)
    db.commit()
    db.refresh(draft)
    return draft


def test_approve_draft_records_hash_and_event(
    client: TestClient,
    db_session: Session,
    admin_headers: dict[str, str],
) -> None:
    draft = make_draft(db_session)

    response = client.post(
        f"/api/drafts/{draft.id}/approve",
        json={"actor": "tester", "reason": "Looks good."},
        headers=admin_headers,
    )

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "approved"
    assert body["approved_content_hash"] == body["content_hash"]
    assert body["approved_at"]
    assert body["approval_metadata"]["actor"] == "tester"

    events = client.get(
        f"/api/drafts/{draft.id}/approval-events",
        headers=admin_headers,
    )
    assert events.status_code == 200
    assert events.json()[-1]["action"] == "approved"


def test_edit_after_approval_invalidates_approval(
    client: TestClient,
    db_session: Session,
    admin_headers: dict[str, str],
) -> None:
    draft = make_draft(db_session)
    approved = client.post(
        f"/api/drafts/{draft.id}/approve",
        json={},
        headers=admin_headers,
    ).json()

    response = client.patch(
        f"/api/drafts/{draft.id}",
        json={"caption": "A completely new caption.", "change_note": "Tone edit."},
        headers=admin_headers,
    )

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "pending_approval"
    assert body["approved_content_hash"] is None
    assert body["approved_at"] is None
    assert body["content_hash"] != approved["content_hash"]
    assert body["revision_count"] == 1

    events = client.get(
        f"/api/drafts/{draft.id}/approval-events",
        headers=admin_headers,
    ).json()
    assert events[-1]["action"] == "approval_revoked"


def test_edit_rejects_invalid_hashtags(
    client: TestClient,
    db_session: Session,
    admin_headers: dict[str, str],
) -> None:
    draft = make_draft(db_session)

    response = client.patch(
        f"/api/drafts/{draft.id}",
        json={"hashtags": ["#AI", "bad-tag!"]},
        headers=admin_headers,
    )

    assert response.status_code == 422


def test_approve_with_wrong_hash_returns_409(
    client: TestClient,
    db_session: Session,
    admin_headers: dict[str, str],
) -> None:
    draft = make_draft(db_session)

    response = client.post(
        f"/api/drafts/{draft.id}/approve",
        json={"expected_content_hash": "0" * 64},
        headers=admin_headers,
    )

    assert response.status_code == 409
    assert response.json() == {
        "detail": "Draft content no longer matches the expected content hash."
    }


def test_reject_requires_reason(
    client: TestClient,
    db_session: Session,
    admin_headers: dict[str, str],
) -> None:
    draft = make_draft(db_session)

    rejected = client.post(
        f"/api/drafts/{draft.id}/reject",
        json={"reason": "The caption needs a clearer call to action."},
        headers=admin_headers,
    )

    assert rejected.status_code == 200
    assert rejected.json()["status"] == "rejected"
    assert "call to action" in rejected.json()["rejection_reason"]

    invalid = client.post(
        f"/api/drafts/{draft.id}/reject",
        json={"reason": "   "},
        headers=admin_headers,
    )
    assert invalid.status_code == 422


def test_admin_endpoints_require_token(
    client: TestClient,
    db_session: Session,
    admin_token: str,
) -> None:
    draft = make_draft(db_session)

    missing = client.patch(
        f"/api/drafts/{draft.id}",
        json={"caption": "New caption."},
    )
    assert missing.status_code == 401

    invalid = client.patch(
        f"/api/drafts/{draft.id}",
        json={"caption": "New caption."},
        headers={"Authorization": "Bearer wrong-token"},
    )
    assert invalid.status_code == 401


def test_admin_endpoints_return_503_without_configuration(
    client: TestClient,
    db_session: Session,
    monkeypatch,
) -> None:
    monkeypatch.setattr(settings, "admin_api_token", None)
    draft = make_draft(db_session)

    response = client.patch(
        f"/api/drafts/{draft.id}",
        json={"caption": "New caption."},
    )

    assert response.status_code == 503
    assert response.json() == {"detail": "Admin API token is not configured."}


def test_approve_rejects_draft_without_image_or_caption(
    client: TestClient,
    db_session: Session,
    admin_headers: dict[str, str],
) -> None:
    draft = ContentDraft(
        prompt="A blank draft.",
        research_sources=[],
        status="draft",
        approval_metadata={},
    )
    db_session.add(draft)
    db_session.commit()
    db_session.refresh(draft)

    response = client.post(
        f"/api/drafts/{draft.id}/approve",
        json={},
        headers=admin_headers,
    )

    assert response.status_code == 422
    assert response.json() == {
        "detail": "Draft must have a caption before approval."
    }
