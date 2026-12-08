from __future__ import annotations

import threading
from datetime import datetime, timedelta, timezone
from typing import Any
from uuid import UUID, uuid4

from fastapi.testclient import TestClient
from sqlalchemy import select
from sqlalchemy.orm import Session

import app.main as main_module
from app.api.routes.workflows import (
    get_auto_post_service_factory,
    get_workflow_runtime,
)
from app.core.config import settings
from app.database.models import (
    ApprovalEvent,
    ContentDraft,
    MetaAccount,
    ScheduledPost,
)
from app.main import app, create_app
from app.scheduler.worker import EmbeddedScheduler
from app.services.draft_service import compute_content_hash
from app.services.instagram_publisher import (
    PublishingPermanentError,
    PublishingService,
)


class StubMetaAuth:
    def get_access_token(self, account: MetaAccount) -> str:
        return "page-token"


class StubPublisher:
    def __init__(self, error: Exception | None = None) -> None:
        self.error = error
        self.create_calls = 0

    def create_container(self, ig_user_id, access_token, image_url, caption):
        self.create_calls += 1
        if self.error is not None:
            raise self.error
        return "container-1"

    def wait_for_container(self, container_id, access_token):
        return "FINISHED"

    def publish_container(self, ig_user_id, access_token, container_id):
        return "media-1"


def make_account(db: Session) -> MetaAccount:
    account = MetaAccount(
        ig_user_id="17890000000000000",
        username="example_account",
        account_type="instagram_business",
        access_token_encrypted="encrypted-token",
        scopes=["instagram_content_publish"],
    )
    db.add(account)
    db.commit()
    return account


def make_pending_draft(db: Session) -> ContentDraft:
    caption = "Five AI tools that help students study smarter."
    hashtags = ["#AI", "#Students"]
    image_url = "https://agent.example.com/api/images/token"
    image_path = "postgres/image-1"
    draft = ContentDraft(
        prompt="Create a post about AI study tools.",
        research_sources=[],
        caption=caption,
        hashtags=hashtags,
        image_url=image_url,
        image_path=image_path,
        image_prompt="Students using AI tools.",
        image_alt_text="Students studying with AI tools.",
        content_format="single_image",
        status="pending_approval",
        approval_metadata={},
        content_hash=compute_content_hash(
            caption=caption,
            hashtags=hashtags,
            image_url=image_url,
            image_path=image_path,
            content_format="single_image",
        ),
    )
    db.add(draft)
    db.commit()
    db.refresh(draft)
    return draft


class FakeRuntime:
    def __init__(self, draft_id: UUID | None, status: str = "completed") -> None:
        self.draft_id = draft_id
        self.status = status
        self.prompts: list[str] = []

    async def start_generation_workflow(self, prompt: str, thread_id=None):
        self.prompts.append(prompt)
        failed = self.status != "completed"
        return {
            "thread_id": str(uuid4()),
            "workflow_status": self.status,
            "user_prompt": prompt,
            "research_query": prompt,
            "research_results": [],
            "draft_id": None if failed else str(self.draft_id),
            "current_step": self.status,
            "error_message": "Gemini rate limited." if failed else None,
            "error_code": "gemini_rate_limit" if failed else None,
        }


def override(runtime: FakeRuntime, publisher: StubPublisher) -> None:
    app.dependency_overrides[get_workflow_runtime] = lambda: runtime
    app.dependency_overrides[get_auto_post_service_factory] = lambda: (
        lambda db: PublishingService(
            db,
            publisher=publisher,
            meta_auth=StubMetaAuth(),
        )
    )


def test_auto_post_publishes_immediately(
    client: TestClient,
    db_session: Session,
    admin_headers: dict[str, str],
) -> None:
    make_account(db_session)
    draft = make_pending_draft(db_session)
    runtime = FakeRuntime(draft.id)
    publisher = StubPublisher()
    override(runtime, publisher)

    response = client.post(
        "/api/workflows/auto-post",
        json={"prompt": "AI study tools", "confirm": True},
        headers=admin_headers,
    )

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["action"] == "published"
    assert body["publish_result"]["publishing_status"] == "published"
    assert body["publish_result"]["media_id"] == "media-1"
    assert runtime.prompts == ["AI study tools"]
    assert publisher.create_calls == 1
    db_session.expire_all()
    refreshed = db_session.get(ContentDraft, draft.id)
    assert refreshed.status == "approved"
    event = db_session.scalar(select(ApprovalEvent))
    assert event.actor == "auto-post:admin-token"


def test_auto_post_schedules_for_future_time(
    client: TestClient,
    db_session: Session,
    admin_headers: dict[str, str],
) -> None:
    make_account(db_session)
    draft = make_pending_draft(db_session)
    publisher = StubPublisher()
    override(FakeRuntime(draft.id), publisher)
    scheduled_at = datetime.now(timezone.utc) + timedelta(hours=2)

    response = client.post(
        "/api/workflows/auto-post",
        json={
            "prompt": "AI study tools",
            "confirm": True,
            "scheduled_at": scheduled_at.isoformat(),
        },
        headers=admin_headers,
    )

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["action"] == "scheduled"
    assert body["scheduled_post"]["publishing_status"] == "scheduled"
    assert publisher.create_calls == 0
    assert db_session.scalar(select(ScheduledPost)) is not None


def test_auto_post_requires_admin_and_confirmation(
    client: TestClient,
    admin_headers: dict[str, str],
) -> None:
    override(FakeRuntime(None), StubPublisher())

    unauthenticated = client.post(
        "/api/workflows/auto-post",
        json={"prompt": "AI study tools", "confirm": True},
    )
    unconfirmed = client.post(
        "/api/workflows/auto-post",
        json={"prompt": "AI study tools"},
        headers=admin_headers,
    )
    past = client.post(
        "/api/workflows/auto-post",
        json={
            "prompt": "AI study tools",
            "confirm": True,
            "scheduled_at": "2020-01-01T00:00:00+00:00",
        },
        headers=admin_headers,
    )

    assert unauthenticated.status_code == 401
    assert unconfirmed.status_code == 422
    assert past.status_code == 422


def test_auto_post_returns_workflow_failure(
    client: TestClient,
    admin_headers: dict[str, str],
) -> None:
    publisher = StubPublisher()
    override(FakeRuntime(None, status="generation_failed"), publisher)

    response = client.post(
        "/api/workflows/auto-post",
        json={"prompt": "AI study tools", "confirm": True},
        headers=admin_headers,
    )

    assert response.status_code == 429
    body = response.json()
    assert body["action"] == "none"
    assert body["error_message"] == "Gemini rate limited."
    assert publisher.create_calls == 0


def test_auto_post_reports_publishing_error_with_draft_id(
    client: TestClient,
    db_session: Session,
    admin_headers: dict[str, str],
) -> None:
    make_account(db_session)
    draft = make_pending_draft(db_session)
    override(
        FakeRuntime(draft.id),
        StubPublisher(error=PublishingPermanentError("Unsupported image.")),
    )

    response = client.post(
        "/api/workflows/auto-post",
        json={"prompt": "AI study tools", "confirm": True},
        headers=admin_headers,
    )

    assert response.status_code == 502
    body = response.json()
    assert body["draft_id"] == str(draft.id)
    assert body["action"] == "none"
    assert "Unsupported image." in body["error_message"]


def test_retry_endpoint_requeues_failed_post(
    client: TestClient,
    db_session: Session,
    admin_headers: dict[str, str],
) -> None:
    make_account(db_session)
    draft = make_pending_draft(db_session)
    override(
        FakeRuntime(draft.id),
        StubPublisher(error=PublishingPermanentError("Temporary Meta issue.")),
    )
    client.post(
        "/api/workflows/auto-post",
        json={"prompt": "AI study tools", "confirm": True},
        headers=admin_headers,
    )
    scheduled_post = db_session.scalar(select(ScheduledPost))
    assert scheduled_post.publishing_status == "failed"

    response = client.post(
        f"/api/scheduled-posts/{scheduled_post.id}/retry",
        headers=admin_headers,
    )

    assert response.status_code == 200, response.text
    assert response.json()["publishing_status"] == "scheduled"


def test_scheduler_status_when_disabled(
    client: TestClient,
    admin_headers: dict[str, str],
) -> None:
    response = client.get("/api/scheduler/status", headers=admin_headers)

    assert response.status_code == 200
    assert response.json()["running"] is False
    assert response.json()["embedded_enabled"] is False


def test_embedded_scheduler_runs_cycles_and_stops() -> None:
    ran = threading.Event()
    calls: list[int] = []

    def cycle() -> dict[str, Any]:
        calls.append(1)
        ran.set()
        return {"claimed": [], "published": [], "failed": [], "uncertain": []}

    scheduler = EmbeddedScheduler(poll_interval_seconds=0.01, cycle=cycle)
    scheduler.start()
    try:
        assert ran.wait(timeout=5)
        assert scheduler.is_running
    finally:
        scheduler.stop(timeout=5)

    assert not scheduler.is_running
    status = scheduler.status()
    assert status["cycles"] >= 1
    assert status["last_result"]["claimed"] == []
    assert calls


def test_embedded_scheduler_survives_cycle_errors() -> None:
    attempts: list[int] = []
    recovered = threading.Event()

    def cycle() -> dict[str, Any]:
        attempts.append(1)
        if len(attempts) == 1:
            raise RuntimeError("database unavailable")
        recovered.set()
        return {"claimed": []}

    scheduler = EmbeddedScheduler(poll_interval_seconds=0.01, cycle=cycle)
    scheduler.start()
    try:
        assert recovered.wait(timeout=5)
    finally:
        scheduler.stop(timeout=5)

    assert len(attempts) >= 2


def test_lifespan_starts_and_stops_embedded_scheduler(monkeypatch) -> None:
    monkeypatch.setattr(settings, "scheduler_embedded_enabled", True)
    monkeypatch.setattr(
        settings,
        "database_url",
        "postgresql+psycopg://user:password@localhost/test",
    )
    events: list[str] = []

    class SpyScheduler:
        def start(self) -> None:
            events.append("start")

        def stop(self) -> None:
            events.append("stop")

    monkeypatch.setattr(main_module, "EmbeddedScheduler", SpyScheduler)

    application = create_app()
    with TestClient(application):
        assert events == ["start"]
        assert isinstance(application.state.scheduler, SpyScheduler)

    assert events == ["start", "stop"]
