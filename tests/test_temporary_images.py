from __future__ import annotations

from datetime import datetime, timedelta, timezone
from urllib.parse import urlparse
from uuid import uuid4

import pytest
from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from app.database.models import (
    ContentDraft,
    ScheduledPost,
    TemporaryImage,
)
from app.scheduler.worker import process_due_posts
from app.schemas.content_plan import ContentPlan
from app.services.gemini_image import GeneratedImage
from app.services.storage import (
    PostgresStorageBackend,
    StorageConfigurationError,
    hash_image_token,
)
from app.services.temporary_images import cleanup_temporary_images

PNG_BYTES = b"\x89PNG\r\n\x1a\n" + b"temporary-image-payload"


def make_factory(db_engine):
    return sessionmaker(
        bind=db_engine,
        autoflush=False,
        expire_on_commit=False,
    )


def make_draft(
    db: Session,
    *,
    status: str = "pending_approval",
    image_path: str | None = None,
    created_at: datetime | None = None,
) -> ContentDraft:
    draft = ContentDraft(
        prompt="Create a temporary image test.",
        research_sources=[],
        status=status,
        caption="A caption.",
        hashtags=["#Test"],
        image_path=image_path,
        image_url=(
            "https://media.example.com/api/images/example"
            if image_path
            else None
        ),
        approval_metadata={},
        created_at=created_at or datetime.now(timezone.utc),
        updated_at=created_at or datetime.now(timezone.utc),
    )
    db.add(draft)
    db.flush()
    return draft


def make_image(
    db: Session,
    *,
    draft: ContentDraft | None = None,
    path: str | None = None,
    created_at: datetime | None = None,
    cleanup_eligible_at: datetime | None = None,
) -> tuple[TemporaryImage, str]:
    token = f"test-token-{uuid4().hex}"
    image = TemporaryImage(
        id=uuid4(),
        draft_id=draft.id if draft is not None else None,
        reference_id=draft.thread_id if draft is not None else None,
        path=path or f"postgres/{uuid4()}",
        token_hash=hash_image_token(token),
        image_data=PNG_BYTES,
        mime_type="image/png",
        size_bytes=len(PNG_BYTES),
        status="active",
        cleanup_eligible_at=cleanup_eligible_at,
        created_at=created_at or datetime.now(timezone.utc),
        updated_at=created_at or datetime.now(timezone.utc),
    )
    db.add(image)
    db.flush()
    return image, token


def test_postgres_storage_saves_bytes_and_serves_tokenized_url(
    db_engine,
    client,
    db_session: Session,
) -> None:
    backend = PostgresStorageBackend(
        make_factory(db_engine),
        public_base_url="https://media.example.com",
    )

    stored = backend.save_image(str(uuid4()), PNG_BYTES, "image/png")

    assert stored.public_url is not None
    assert stored.public_url.startswith(
        "https://media.example.com/api/images/"
    )
    assert stored.storage_backend == "postgres"
    token = urlparse(stored.public_url).path.rsplit("/", 1)[-1]

    response = client.get(f"/api/images/{token}")

    assert response.status_code == 200
    assert response.content == PNG_BYTES
    assert response.headers["content-type"] == "image/png"
    assert response.headers["cache-control"] == "no-store"

    image = db_session.scalar(select(TemporaryImage))
    assert image is not None
    assert image.path == stored.path
    assert image.size_bytes == len(PNG_BYTES)
    assert image.image_data == PNG_BYTES


def test_postgres_storage_requires_public_base_url(
    db_engine,
    db_session: Session,
) -> None:
    backend = PostgresStorageBackend(make_factory(db_engine))

    with pytest.raises(StorageConfigurationError):
        backend.save_image(str(uuid4()), PNG_BYTES, "image/png")

    assert db_session.scalar(select(TemporaryImage)) is None


def test_public_image_endpoint_returns_404_for_unknown_token(
    client,
) -> None:
    response = client.get(f"/api/images/{'x' * 43}")

    assert response.status_code == 404


def test_cleanup_deletes_orphan_image_and_is_idempotent(
    client,
    db_session: Session,
) -> None:
    now = datetime.now(timezone.utc)
    image, token = make_image(
        db_session,
        created_at=now - timedelta(days=2),
    )
    db_session.commit()

    first = cleanup_temporary_images(db_session, now=now)

    assert first.deleted == 1
    db_session.refresh(image)
    assert image.status == "deleted"
    assert image.image_data is None
    assert image.deleted_at is not None
    assert client.get(f"/api/images/{token}").status_code == 404

    image_id = image.id
    second = cleanup_temporary_images(db_session, now=now)
    assert second.deleted == 0
    assert db_session.get(TemporaryImage, image_id).status == "deleted"


def test_cleanup_retains_pending_and_approved_images(
    db_session: Session,
) -> None:
    now = datetime.now(timezone.utc)
    old = now - timedelta(days=10)
    pending_path = "postgres/pending"
    approved_path = "postgres/approved"
    pending_draft = make_draft(
        db_session,
        status="pending_approval",
        image_path=pending_path,
        created_at=old,
    )
    approved_draft = make_draft(
        db_session,
        status="approved",
        image_path=approved_path,
        created_at=old,
    )
    pending_image, _ = make_image(
        db_session,
        draft=pending_draft,
        path=pending_path,
        created_at=old,
        cleanup_eligible_at=now - timedelta(minutes=1),
    )
    approved_image, _ = make_image(
        db_session,
        draft=approved_draft,
        path=approved_path,
        created_at=old,
        cleanup_eligible_at=now - timedelta(minutes=1),
    )
    db_session.commit()

    result = cleanup_temporary_images(db_session, now=now)

    assert result.deleted == 0
    assert result.retained == 2
    assert pending_image.status == "active"
    assert approved_image.status == "active"
    assert pending_image.cleanup_eligible_at is None
    assert approved_image.cleanup_eligible_at is None


def test_cleanup_deletes_rejected_draft_image(
    db_session: Session,
) -> None:
    now = datetime.now(timezone.utc)
    image_path = "postgres/rejected"
    draft = make_draft(
        db_session,
        status="rejected",
        image_path=image_path,
        created_at=now - timedelta(days=2),
    )
    image, _ = make_image(
        db_session,
        draft=draft,
        path=image_path,
        created_at=now - timedelta(days=2),
        cleanup_eligible_at=now - timedelta(minutes=1),
    )
    db_session.commit()

    result = cleanup_temporary_images(db_session, now=now)

    assert result.deleted == 1
    db_session.refresh(image)
    assert image.status == "deleted"
    assert image.image_data is None


def test_cleanup_retains_failed_and_uncertain_publishing(
    db_session: Session,
) -> None:
    now = datetime.now(timezone.utc)
    old = now - timedelta(days=2)
    failed_path = "postgres/failed"
    uncertain_path = "postgres/uncertain"
    failed_draft = make_draft(
        db_session,
        status="approved",
        image_path=failed_path,
        created_at=old,
    )
    uncertain_draft = make_draft(
        db_session,
        status="approved",
        image_path=uncertain_path,
        created_at=old,
    )
    failed_image, _ = make_image(
        db_session,
        draft=failed_draft,
        path=failed_path,
        created_at=old,
        cleanup_eligible_at=now - timedelta(minutes=1),
    )
    uncertain_image, _ = make_image(
        db_session,
        draft=uncertain_draft,
        path=uncertain_path,
        created_at=old,
        cleanup_eligible_at=now - timedelta(minutes=1),
    )
    db_session.add_all(
        [
            ScheduledPost(
                draft_id=failed_draft.id,
                publishing_mode="instant",
                approval_status="approved",
                publishing_status="failed",
                completed_at=old,
            ),
            ScheduledPost(
                draft_id=uncertain_draft.id,
                publishing_mode="instant",
                approval_status="approved",
                publishing_status="uncertain",
                completed_at=old,
            ),
        ]
    )
    db_session.commit()

    result = cleanup_temporary_images(db_session, now=now)

    assert result.deleted == 0
    assert result.retained == 2
    assert failed_image.status == "active"
    assert uncertain_image.status == "active"
    assert failed_image.cleanup_eligible_at is None
    assert uncertain_image.cleanup_eligible_at is None


def test_cleanup_retains_active_scheduled_image(
    db_session: Session,
) -> None:
    now = datetime.now(timezone.utc)
    old = now - timedelta(days=2)
    image_path = "postgres/scheduled"
    draft = make_draft(
        db_session,
        status="approved",
        image_path=image_path,
        created_at=old,
    )
    image, _ = make_image(
        db_session,
        draft=draft,
        path=image_path,
        created_at=old,
        cleanup_eligible_at=now - timedelta(minutes=1),
    )
    db_session.add(
        ScheduledPost(
            draft_id=draft.id,
            publishing_mode="scheduled",
            scheduled_at=now + timedelta(hours=1),
            approval_status="approved",
            publishing_status="scheduled",
        )
    )
    db_session.commit()

    result = cleanup_temporary_images(db_session, now=now)

    assert result.deleted == 0
    assert result.retained == 1
    assert image.status == "active"


def test_cleanup_deletes_published_image_after_grace(
    db_session: Session,
) -> None:
    now = datetime.now(timezone.utc)
    image_path = "postgres/published"
    draft = make_draft(
        db_session,
        status="approved",
        image_path=image_path,
        created_at=now - timedelta(days=2),
    )
    image, _ = make_image(
        db_session,
        draft=draft,
        path=image_path,
        created_at=now - timedelta(days=2),
        cleanup_eligible_at=now - timedelta(minutes=1),
    )
    scheduled_post = ScheduledPost(
        draft_id=draft.id,
        publishing_mode="instant",
        approval_status="approved",
        publishing_status="published",
        completed_at=now - timedelta(hours=2),
    )
    db_session.add(scheduled_post)
    db_session.commit()

    early = cleanup_temporary_images(
        db_session,
        now=now - timedelta(minutes=90),
        published_grace_seconds=3600,
    )
    assert early.deleted == 0
    db_session.refresh(image)
    assert image.status == "active"

    later = cleanup_temporary_images(
        db_session,
        now=now,
        published_grace_seconds=3600,
    )
    assert later.deleted == 1
    db_session.refresh(image)
    assert image.status == "deleted"


def test_scheduler_worker_runs_image_cleanup(
    db_engine,
    db_session: Session,
) -> None:
    now = datetime.now(timezone.utc)
    image, _ = make_image(
        db_session,
        created_at=now - timedelta(days=2),
    )
    db_session.commit()
    factory = make_factory(db_engine)

    result = process_due_posts(factory, now=now)

    assert result["images_scanned"] == 1
    assert result["images_deleted"] == 1
    with factory() as session:
        cleaned = session.get(TemporaryImage, image.id)
        assert cleaned is not None
        assert cleaned.status == "deleted"


class StubImageService:
    def generate_image(self, prompt: str) -> GeneratedImage:
        return GeneratedImage(
            image_bytes=PNG_BYTES,
            mime_type="image/png",
            model="test-image",
            prompt=prompt,
        )

    def close(self) -> None:
        pass


def test_regeneration_links_new_image_and_marks_old_replaced(
    db_engine,
    client,
    db_session: Session,
    admin_headers: dict[str, str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    plan = ContentPlan(
        topic="Temporary images",
        target_audience="Testers",
        content_angle="Lifecycle",
        content_type="single_image",
        visual_concept="A database storing an image.",
        key_points=["One", "Two", "Three"],
        suggested_caption_direction="Clear",
        suggested_tone="Direct",
    )
    draft = ContentDraft(
        prompt="Create a temporary image test.",
        research_sources=[],
        content_plan=plan.model_dump(mode="json"),
        caption="Old caption.",
        hashtags=["#Old"],
        image_path="postgres/old-image",
        image_url="https://media.example.com/api/images/old",
        image_prompt="Old prompt.",
        image_alt_text="Old alt text.",
        content_format="single_image",
        status="approved",
        approval_metadata={},
    )
    db_session.add(draft)
    db_session.flush()
    old_image_url = draft.image_url
    old_image, _ = make_image(
        db_session,
        draft=draft,
        path="postgres/old-image",
    )
    db_session.commit()

    storage = PostgresStorageBackend(
        make_factory(db_engine),
        public_base_url="https://media.example.com",
    )
    monkeypatch.setattr(
        "app.api.routes.drafts.get_gemini_image_service",
        lambda: StubImageService(),
    )
    monkeypatch.setattr(
        "app.api.routes.drafts.get_storage_service",
        lambda: storage,
    )

    response = client.post(
        f"/api/drafts/{draft.id}/regenerate",
        json={"regenerate_content": False, "regenerate_image": True},
        headers=admin_headers,
    )

    assert response.status_code == 200
    body = response.json()
    assert body["image_url"].startswith(
        "https://media.example.com/api/images/"
    )
    assert body["image_url"] != old_image_url

    db_session.expire_all()
    db_session.refresh(old_image)
    assert old_image.cleanup_reason == "replaced"
    assert old_image.cleanup_eligible_at is not None
    images = db_session.scalars(
        select(TemporaryImage).where(TemporaryImage.draft_id == draft.id)
    ).all()
    assert len(images) == 2
    current = next(
        image for image in images if image.path == body["image_path"]
    )
    assert current.status == "active"
    assert current.cleanup_eligible_at is None
