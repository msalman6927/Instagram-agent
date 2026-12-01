from __future__ import annotations

from datetime import datetime, timedelta, timezone

from cryptography.fernet import Fernet
from fastapi.testclient import TestClient
from sqlalchemy.orm import Session

from app.api.routes.meta import get_meta_auth_service
from app.api.routes.publishing import get_publishing_service
from app.database.models import ContentDraft, MetaAccount
from app.main import app
from app.services.draft_service import approve_draft
from app.services.instagram_publisher import PublishOutcome
from app.services.meta_auth import MetaAuthService, TokenCipher


def make_approved_draft(db: Session) -> ContentDraft:
    draft = ContentDraft(
        prompt="A publishing test.",
        research_sources=[],
        caption="Publishing test caption.",
        hashtags=["#Test"],
        image_url="https://cdn.example.com/image.png",
        image_path="media/image.png",
        content_format="single_image",
        status="draft",
        approval_metadata={},
    )
    db.add(draft)
    db.flush()
    approve_draft(draft, actor="tester")
    db.commit()
    db.refresh(draft)
    return draft


def test_schedule_list_and_cancel_post(
    client: TestClient,
    db_session: Session,
    admin_headers: dict[str, str],
) -> None:
    draft = make_approved_draft(db_session)
    scheduled_at = datetime.now(timezone.utc) + timedelta(hours=1)

    created = client.post(
        "/api/scheduled-posts",
        json={
            "draft_id": str(draft.id),
            "scheduled_at": scheduled_at.isoformat(),
        },
        headers=admin_headers,
    )

    assert created.status_code == 201
    scheduled_post = created.json()
    assert scheduled_post["publishing_status"] == "scheduled"
    assert scheduled_post["approval_status"] == "approved"
    assert scheduled_post["idempotency_key"].startswith(f"draft:{draft.id}:")

    listed = client.get("/api/scheduled-posts", headers=admin_headers)
    assert listed.status_code == 200
    assert [item["id"] for item in listed.json()] == [scheduled_post["id"]]

    cancelled = client.post(
        f"/api/scheduled-posts/{scheduled_post['id']}/cancel",
        params={"reason": "No longer needed."},
        headers=admin_headers,
    )
    assert cancelled.status_code == 200
    assert cancelled.json()["publishing_status"] == "cancelled"


def test_schedule_requires_admin(
    client: TestClient,
    db_session: Session,
    admin_token: str,
) -> None:
    draft = make_approved_draft(db_session)
    scheduled_at = datetime.now(timezone.utc) + timedelta(hours=1)

    response = client.post(
        "/api/scheduled-posts",
        json={
            "draft_id": str(draft.id),
            "scheduled_at": scheduled_at.isoformat(),
        },
    )

    assert response.status_code == 401


def test_publish_now_requires_confirmation(
    client: TestClient,
    db_session: Session,
    admin_headers: dict[str, str],
) -> None:
    draft = make_approved_draft(db_session)

    response = client.post(
        "/api/publish",
        json={"draft_id": str(draft.id)},
        headers=admin_headers,
    )

    assert response.status_code == 422


def test_publish_now_endpoint_returns_outcome(
    client: TestClient,
    db_session: Session,
    admin_headers: dict[str, str],
) -> None:
    draft = make_approved_draft(db_session)

    class FakePublishingService:
        def publish_now(self, draft_id):
            return PublishOutcome(
                scheduled_post_id=draft.id,
                publishing_status="published",
                media_id="media-123",
                container_id="container-123",
            )

    app.dependency_overrides[get_publishing_service] = (
        lambda: FakePublishingService()
    )
    try:
        response = client.post(
            "/api/publish",
            json={"draft_id": str(draft.id), "confirm": True},
            headers=admin_headers,
        )
    finally:
        app.dependency_overrides.pop(get_publishing_service, None)

    assert response.status_code == 200
    assert response.json()["publishing_status"] == "published"
    assert response.json()["media_id"] == "media-123"


def test_meta_connect_url_and_missing_account(
    client: TestClient,
    admin_headers: dict[str, str],
) -> None:
    service = MetaAuthService(
        app_id="app-id",
        app_secret="app-secret",
        redirect_uri="https://example.com/api/meta/callback",
        api_version="v26.0",
        cipher=TokenCipher(Fernet.generate_key().decode()),
    )
    app.dependency_overrides[get_meta_auth_service] = lambda: service
    try:
        connect = client.get(
            "/api/meta/connect-url",
            headers=admin_headers,
        )
        account = client.get("/api/meta/account", headers=admin_headers)
    finally:
        app.dependency_overrides.pop(get_meta_auth_service, None)

    assert connect.status_code == 200
    assert connect.json()["authorization_url"].startswith(
        "https://www.facebook.com/v26.0/dialog/oauth?"
    )
    assert account.status_code == 404
    assert account.json() == {
        "detail": "No Instagram account is connected."
    }


def test_meta_callback_connects_account_and_closes_service(
    client: TestClient,
    db_session: Session,
) -> None:
    account = MetaAccount(
        ig_user_id="17890000000000000",
        username="example_account",
        account_type="instagram_business",
        access_token_encrypted="encrypted-token",
        scopes=["instagram_content_publish"],
    )
    db_session.add(account)
    db_session.commit()
    db_session.refresh(account)

    class FakeMetaService:
        def __init__(self) -> None:
            self.closed = False

        def verify_state(self, state: str) -> None:
            assert state == "valid-state"

        def connect(self, db, code: str):
            assert code == "oauth-code"
            return account

        def close(self) -> None:
            self.closed = True

    service = FakeMetaService()
    app.dependency_overrides[get_meta_auth_service] = lambda: service
    try:
        response = client.get(
            "/api/meta/callback",
            params={"code": "oauth-code", "state": "valid-state"},
        )
    finally:
        app.dependency_overrides.pop(get_meta_auth_service, None)

    assert response.status_code == 200
    assert response.json()["connected"] is True
    assert response.json()["account"]["username"] == "example_account"
    assert service.closed is True
