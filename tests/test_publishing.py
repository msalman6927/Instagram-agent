from __future__ import annotations

from datetime import datetime, timedelta, timezone
from uuid import uuid4

import pytest
from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from app.database.models import (
    ContentDraft,
    MetaAccount,
    PublishingAttempt,
    ScheduledPost,
    TemporaryImage,
)
from app.scheduler.worker import process_due_posts
from app.services.draft_service import approve_draft, update_draft_content
from app.services.instagram_publisher import (
    InstagramAPIClient,
    PublishingApprovalError,
    PublishingConfigurationError,
    PublishingPermanentError,
    PublishingService,
    PublishingStateError,
    PublishingTransientError,
    PublishingUncertainError,
    PublishingValidationError,
)
from app.services.meta_auth import MetaConfigurationError
from app.services.storage import hash_image_token


class StubMetaAuth:
    def get_access_token(self, account: MetaAccount) -> str:
        return "page-token"


class FailingMetaAuth:
    def get_access_token(self, account: MetaAccount) -> str:
        raise MetaConfigurationError("Missing encryption key.")


class StubPublisher:
    def __init__(
        self,
        error: Exception | None = None,
        fail_times: int = 0,
    ) -> None:
        self.error = error
        self.fail_times = fail_times
        self.create_calls = 0
        self.publish_calls = 0
        self.container_calls = 0

    def create_container(self, ig_user_id, access_token, image_url, caption):
        self.create_calls += 1
        if self.error is not None and (
            self.fail_times == 0 or self.create_calls <= self.fail_times
        ):
            raise self.error
        return "container-1"

    def wait_for_container(self, container_id, access_token):
        self.container_calls += 1
        return "FINISHED"

    def publish_container(self, ig_user_id, access_token, container_id):
        self.publish_calls += 1
        return "media-1"


class InvalidJSONResponse:
    status_code = 200

    def json(self) -> dict:
        raise ValueError("not json")


class InvalidJSONClient:
    def request(self, *args, **kwargs) -> InvalidJSONResponse:
        return InvalidJSONResponse()


def test_instagram_publish_invalid_json_is_uncertain() -> None:
    api = InstagramAPIClient(client=InvalidJSONClient())

    with pytest.raises(PublishingUncertainError):
        api.publish_container("ig-user", "token", "container")


def test_instagram_status_invalid_json_is_permanent() -> None:
    api = InstagramAPIClient(client=InvalidJSONClient())

    with pytest.raises(PublishingPermanentError):
        api.get_container_status("container", "token")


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
    db.refresh(account)
    return account


def make_approved_draft(
    db: Session,
    *,
    image_url: str = "https://cdn.example.com/image.png",
    caption: str = "Five AI tools that help students study smarter.",
    hashtags: list[str] | None = None,
) -> ContentDraft:
    draft = ContentDraft(
        prompt="Create a post about AI study tools.",
        research_sources=[],
        caption=caption,
        hashtags=hashtags or ["#AI", "#Students"],
        image_url=image_url,
        image_path="media/image.png",
        image_prompt="Students using AI tools.",
        image_alt_text="Students studying with AI tools.",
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


def make_service(db: Session, publisher: StubPublisher) -> PublishingService:
    return PublishingService(
        db,
        publisher=publisher,
        meta_auth=StubMetaAuth(),
    )


def test_publish_now_publishes_approved_draft(db_session: Session) -> None:
    make_account(db_session)
    draft = make_approved_draft(db_session)
    publisher = StubPublisher()
    service = make_service(db_session, publisher)

    outcome = service.publish_now(draft.id)

    assert outcome.publishing_status == "published"
    assert outcome.media_id == "media-1"
    assert publisher.create_calls == 1
    assert publisher.publish_calls == 1

    scheduled_post = db_session.scalar(select(ScheduledPost))
    assert scheduled_post is not None
    assert scheduled_post.publishing_status == "published"
    assert scheduled_post.completed_at is not None
    attempts = db_session.scalars(select(PublishingAttempt)).all()
    assert len(attempts) == 1
    assert attempts[0].status == "succeeded"
    assert attempts[0].media_id == "media-1"

    duplicate = service.publish_now(draft.id)
    assert duplicate.publishing_status == "published"
    assert publisher.create_calls == 1
    assert len(db_session.scalars(select(PublishingAttempt)).all()) == 1


def test_publish_now_marks_current_image_for_cleanup(
    db_session: Session,
) -> None:
    make_account(db_session)
    draft = make_approved_draft(db_session)
    image = TemporaryImage(
        id=uuid4(),
        draft_id=draft.id,
        path=draft.image_path,
        token_hash=hash_image_token("publish-test-token"),
        image_data=b"image-bytes",
        mime_type="image/png",
        size_bytes=11,
        status="active",
    )
    db_session.add(image)
    db_session.commit()
    before = datetime.now(timezone.utc)

    outcome = make_service(db_session, StubPublisher()).publish_now(draft.id)

    assert outcome.publishing_status == "published"
    db_session.refresh(image)
    assert image.cleanup_reason == "published"
    assert image.cleanup_eligible_at is not None
    eligible_at = image.cleanup_eligible_at
    if eligible_at.tzinfo is None:
        eligible_at = eligible_at.replace(tzinfo=timezone.utc)
    assert eligible_at > before


def test_publish_now_requires_approval(db_session: Session) -> None:
    make_account(db_session)
    draft = ContentDraft(
        prompt="Unapproved.",
        research_sources=[],
        caption="Not approved.",
        hashtags=["#AI"],
        image_url="https://cdn.example.com/image.png",
        content_format="single_image",
        status="pending_approval",
        approval_metadata={},
    )
    db_session.add(draft)
    db_session.commit()
    publisher = StubPublisher()

    with pytest.raises(PublishingApprovalError):
        make_service(db_session, publisher).publish_now(draft.id)

    assert publisher.create_calls == 0


def test_publish_now_marks_token_configuration_failure_as_failed(
    db_session: Session,
) -> None:
    make_account(db_session)
    draft = make_approved_draft(db_session)
    service = PublishingService(
        db_session,
        publisher=StubPublisher(),
        meta_auth=FailingMetaAuth(),
    )

    with pytest.raises(PublishingConfigurationError):
        service.publish_now(draft.id)

    scheduled_post = db_session.scalar(select(ScheduledPost))
    assert scheduled_post is not None
    assert scheduled_post.publishing_status == "failed"
    assert scheduled_post.completed_at is not None
    assert scheduled_post.lease_owner is None


def test_publish_now_requires_public_https_image(db_session: Session) -> None:
    make_account(db_session)
    draft = make_approved_draft(
        db_session,
        image_url="http://cdn.example.com/image.png",
    )
    publisher = StubPublisher()

    with pytest.raises(PublishingValidationError):
        make_service(db_session, publisher).publish_now(draft.id)

    assert publisher.create_calls == 0


def test_schedule_rejects_combined_caption_over_instagram_limit(
    db_session: Session,
) -> None:
    make_account(db_session)
    draft = make_approved_draft(
        db_session,
        caption="a" * 2200,
        hashtags=["#AI"],
    )
    service = make_service(db_session, StubPublisher())

    with pytest.raises(PublishingValidationError):
        service.create_scheduled_post(
            draft.id,
            datetime.now(timezone.utc) + timedelta(hours=1),
        )

    assert db_session.scalar(select(ScheduledPost)) is None


def test_publish_now_rejects_combined_caption_over_instagram_limit(
    db_session: Session,
) -> None:
    make_account(db_session)
    draft = make_approved_draft(
        db_session,
        caption="a" * 2200,
        hashtags=["#AI"],
    )
    publisher = StubPublisher()

    with pytest.raises(PublishingValidationError):
        make_service(db_session, publisher).publish_now(draft.id)

    assert publisher.create_calls == 0
    assert db_session.scalar(select(ScheduledPost)) is None


def test_transient_failure_can_be_retried(db_session: Session) -> None:
    make_account(db_session)
    draft = make_approved_draft(db_session)
    publisher = StubPublisher(
        error=PublishingTransientError(),
        fail_times=1,
    )
    service = make_service(db_session, publisher)

    with pytest.raises(PublishingTransientError):
        service.publish_now(draft.id)

    scheduled_post = db_session.scalar(select(ScheduledPost))
    assert scheduled_post is not None
    assert scheduled_post.publishing_status == "scheduled"
    assert scheduled_post.attempt_count == 1

    outcome = service.publish_scheduled_post(
        scheduled_post.id,
        ignore_schedule_time=True,
    )

    assert outcome.publishing_status == "published"
    assert scheduled_post.attempt_count == 2
    attempts = db_session.scalars(
        select(PublishingAttempt).order_by(PublishingAttempt.attempt_number)
    ).all()
    assert [attempt.status for attempt in attempts] == ["failed", "succeeded"]


def test_uncertain_failure_is_not_retried(db_session: Session) -> None:
    make_account(db_session)
    draft = make_approved_draft(db_session)
    publisher = StubPublisher(
        error=PublishingUncertainError(),
        fail_times=0,
    )
    service = make_service(db_session, publisher)

    with pytest.raises(PublishingUncertainError):
        service.publish_now(draft.id)

    scheduled_post = db_session.scalar(select(ScheduledPost))
    assert scheduled_post is not None
    assert scheduled_post.publishing_status == "uncertain"
    assert scheduled_post.attempt_count == 1

    with pytest.raises(PublishingUncertainError):
        service.publish_scheduled_post(
            scheduled_post.id,
            ignore_schedule_time=True,
        )
    assert publisher.create_calls == 1

    with pytest.raises(PublishingStateError):
        service.cancel_scheduled_post(scheduled_post.id)
    assert scheduled_post.publishing_status == "uncertain"


def test_in_progress_post_cannot_be_published_again(
    db_session: Session,
) -> None:
    make_account(db_session)
    draft = make_approved_draft(db_session)
    publisher = StubPublisher()
    service = make_service(db_session, publisher)
    scheduled_post = service.create_scheduled_post(
        draft.id,
        datetime.now(timezone.utc) + timedelta(hours=1),
    )
    scheduled_post.publishing_status = "publishing"
    db_session.commit()

    with pytest.raises(PublishingStateError):
        service.publish_scheduled_post(
            scheduled_post.id,
            ignore_schedule_time=True,
        )

    assert publisher.create_calls == 0


def test_editing_after_scheduling_blocks_publishing(db_session: Session) -> None:
    make_account(db_session)
    draft = make_approved_draft(db_session)
    publisher = StubPublisher()
    service = make_service(db_session, publisher)
    scheduled_post = service.create_scheduled_post(
        draft.id,
        datetime.now(timezone.utc) + timedelta(hours=1),
    )

    update_draft_content(
        draft,
        caption="Edited after approval.",
        hashtags=None,
        image_prompt=None,
        image_alt_text=None,
        image_url=None,
        content_format=None,
        change_note="Edited.",
        fields_set={"caption"},
    )
    db_session.commit()

    with pytest.raises(PublishingApprovalError):
        service.publish_scheduled_post(
            scheduled_post.id,
            ignore_schedule_time=True,
        )

    assert scheduled_post.publishing_status == "failed"
    assert publisher.create_calls == 0


def test_schedule_requires_future_time(db_session: Session) -> None:
    make_account(db_session)
    draft = make_approved_draft(db_session)
    service = make_service(db_session, StubPublisher())

    with pytest.raises(PublishingValidationError):
        service.create_scheduled_post(
            draft.id,
            datetime.now(timezone.utc) - timedelta(minutes=1),
        )


def test_schedule_requires_timezone_aware_datetime(db_session: Session) -> None:
    make_account(db_session)
    draft = make_approved_draft(db_session)
    service = make_service(db_session, StubPublisher())

    with pytest.raises(PublishingValidationError):
        service.create_scheduled_post(
            draft.id,
            datetime.now() + timedelta(hours=1),
        )


def test_scheduled_post_can_be_cancelled(db_session: Session) -> None:
    make_account(db_session)
    draft = make_approved_draft(db_session)
    service = make_service(db_session, StubPublisher())
    scheduled_post = service.create_scheduled_post(
        draft.id,
        datetime.now(timezone.utc) + timedelta(hours=1),
    )

    cancelled = service.cancel_scheduled_post(scheduled_post.id, "Changed plans.")

    assert cancelled.publishing_status == "cancelled"
    assert cancelled.cancel_reason == "Changed plans."

    with pytest.raises(PublishingStateError):
        service.publish_scheduled_post(
            scheduled_post.id,
            ignore_schedule_time=True,
        )

    rescheduled = service.create_scheduled_post(
        draft.id,
        datetime.now(timezone.utc) + timedelta(hours=2),
    )
    assert rescheduled.id != scheduled_post.id
    assert rescheduled.publishing_status == "scheduled"


def test_worker_publishes_due_posts(db_engine, db_session: Session) -> None:
    make_account(db_session)
    draft = make_approved_draft(db_session)
    publisher = StubPublisher()
    service = make_service(db_session, publisher)
    scheduled_post = service.create_scheduled_post(
        draft.id,
        datetime.now(timezone.utc) + timedelta(hours=1),
    )
    scheduled_post.scheduled_at = datetime.now(timezone.utc) - timedelta(minutes=1)
    db_session.commit()
    scheduled_post_id = scheduled_post.id

    factory = sessionmaker(
        bind=db_engine,
        autoflush=False,
        expire_on_commit=False,
    )

    result = process_due_posts(
        factory,
        publishing_service_factory=lambda session: make_service(
            session,
            publisher,
        ),
    )

    assert str(scheduled_post_id) in result["published"]
    with factory() as session:
        published = session.get(ScheduledPost, scheduled_post_id)
        assert published is not None
        assert published.publishing_status == "published"


def test_worker_does_not_publish_future_posts(
    db_engine,
    db_session: Session,
) -> None:
    make_account(db_session)
    draft = make_approved_draft(db_session)
    publisher = StubPublisher()
    service = make_service(db_session, publisher)
    scheduled_post = service.create_scheduled_post(
        draft.id,
        datetime.now(timezone.utc) + timedelta(hours=2),
    )
    scheduled_post_id = scheduled_post.id

    factory = sessionmaker(
        bind=db_engine,
        autoflush=False,
        expire_on_commit=False,
    )
    result = process_due_posts(
        factory,
        publishing_service_factory=lambda session: make_service(
            session,
            publisher,
        ),
    )

    assert result["claimed"] == []
    assert publisher.create_calls == 0
    with factory() as session:
        future = session.get(ScheduledPost, scheduled_post_id)
        assert future is not None
        assert future.publishing_status == "scheduled"


def test_worker_marks_expired_publishing_lease_uncertain(
    db_engine,
    db_session: Session,
) -> None:
    make_account(db_session)
    draft = make_approved_draft(db_session)
    publisher = StubPublisher()
    service = make_service(db_session, publisher)
    scheduled_post = service.create_scheduled_post(
        draft.id,
        datetime.now(timezone.utc) + timedelta(hours=1),
    )
    scheduled_post.publishing_status = "publishing"
    scheduled_post.lease_owner = "dead-worker"
    scheduled_post.lease_expires_at = datetime.now(timezone.utc) - timedelta(
        minutes=5
    )
    scheduled_post.scheduled_at = datetime.now(timezone.utc) - timedelta(
        minutes=10
    )
    db_session.commit()
    scheduled_post_id = scheduled_post.id

    factory = sessionmaker(
        bind=db_engine,
        autoflush=False,
        expire_on_commit=False,
    )
    result = process_due_posts(
        factory,
        publishing_service_factory=lambda session: make_service(
            session,
            publisher,
        ),
    )

    assert result["claimed"] == []
    assert publisher.create_calls == 0
    with factory() as session:
        uncertain = session.get(ScheduledPost, scheduled_post_id)
        assert uncertain is not None
        assert uncertain.publishing_status == "uncertain"


def test_worker_survives_publishing_service_factory_failure(
    db_engine,
    db_session: Session,
) -> None:
    make_account(db_session)
    draft = make_approved_draft(db_session)
    service = make_service(db_session, StubPublisher())
    scheduled_post = service.create_scheduled_post(
        draft.id,
        datetime.now(timezone.utc) + timedelta(hours=1),
    )
    scheduled_post.scheduled_at = datetime.now(timezone.utc) - timedelta(
        minutes=1
    )
    db_session.commit()
    scheduled_post_id = scheduled_post.id

    factory = sessionmaker(
        bind=db_engine,
        autoflush=False,
        expire_on_commit=False,
    )

    def failing_factory(session):
        raise RuntimeError("factory failed")

    result = process_due_posts(
        factory,
        publishing_service_factory=failing_factory,
    )

    assert result["claimed"] == [str(scheduled_post_id)]
    assert result["failed"] == [str(scheduled_post_id)]
    assert result["published"] == []


def test_token_error_during_publish_marks_post_failed_not_stuck(
    db_session: Session,
) -> None:
    make_account(db_session)
    draft = make_approved_draft(db_session)
    publisher = StubPublisher(
        error=PublishingConfigurationError(
            "The stored Instagram access token is invalid or expired."
        )
    )
    service = make_service(db_session, publisher)

    with pytest.raises(PublishingConfigurationError):
        service.publish_now(draft.id)

    scheduled_post = db_session.scalar(select(ScheduledPost))
    assert scheduled_post is not None
    assert scheduled_post.publishing_status == "failed"
    assert scheduled_post.lease_owner is None
    assert scheduled_post.lease_expires_at is None
    assert "invalid or expired" in (scheduled_post.last_error or "")
    attempt = db_session.scalar(select(PublishingAttempt))
    assert attempt is not None
    assert attempt.status == "failed"
    assert attempt.finished_at is not None


def test_permanent_error_keeps_meta_reason_in_last_error(
    db_session: Session,
) -> None:
    make_account(db_session)
    draft = make_approved_draft(db_session)
    publisher = StubPublisher(
        error=PublishingPermanentError("The aspect ratio is not supported.")
    )

    with pytest.raises(PublishingPermanentError):
        make_service(db_session, publisher).publish_now(draft.id)

    scheduled_post = db_session.scalar(select(ScheduledPost))
    assert scheduled_post.publishing_status == "failed"
    assert "Instagram rejected the publishing request." in scheduled_post.last_error
    assert "aspect ratio is not supported" in scheduled_post.last_error
    attempt = db_session.scalar(select(PublishingAttempt))
    assert "aspect ratio is not supported" in attempt.error_message


def test_publish_now_requires_connected_account(db_session: Session) -> None:
    draft = make_approved_draft(db_session)
    publisher = StubPublisher()

    with pytest.raises(PublishingConfigurationError):
        make_service(db_session, publisher).publish_now(draft.id)

    assert db_session.scalar(select(ScheduledPost)) is None
    assert publisher.create_calls == 0


def test_schedule_requires_public_https_image(db_session: Session) -> None:
    make_account(db_session)
    draft = make_approved_draft(
        db_session,
        image_url="http://localhost:8000/api/images/token",
    )

    with pytest.raises(PublishingValidationError):
        make_service(db_session, StubPublisher()).create_scheduled_post(
            draft.id,
            datetime.now(timezone.utc) + timedelta(hours=1),
        )


def test_worker_marks_post_failed_when_no_account_is_connected(
    db_engine, db_session: Session
) -> None:
    draft = make_approved_draft(db_session)
    publisher = StubPublisher()
    service = make_service(db_session, publisher)
    scheduled_post = service.create_scheduled_post(
        draft.id,
        datetime.now(timezone.utc) + timedelta(minutes=1),
    )
    scheduled_post.scheduled_at = datetime.now(timezone.utc) - timedelta(minutes=1)
    db_session.commit()
    factory = sessionmaker(bind=db_engine, autoflush=False, expire_on_commit=False)

    result = process_due_posts(
        factory,
        publishing_service_factory=lambda db: make_service(db, publisher),
        cleanup_images=False,
    )

    assert result["failed"] == [str(scheduled_post.id)]
    db_session.expire_all()
    refreshed = db_session.get(ScheduledPost, scheduled_post.id)
    assert refreshed.publishing_status == "failed"
    assert "No Instagram account is connected" in refreshed.last_error

    # The worker must not keep re-claiming the failed post every cycle.
    again = process_due_posts(
        factory,
        publishing_service_factory=lambda db: make_service(db, publisher),
        cleanup_images=False,
    )
    assert again["claimed"] == []


def test_failed_post_can_be_retried_and_published(db_session: Session) -> None:
    make_account(db_session)
    draft = make_approved_draft(db_session)
    publisher = StubPublisher(error=PublishingPermanentError("boom"), fail_times=1)
    service = make_service(db_session, publisher)

    with pytest.raises(PublishingPermanentError):
        service.publish_now(draft.id)
    scheduled_post = db_session.scalar(select(ScheduledPost))
    assert scheduled_post.publishing_status == "failed"

    retried = service.retry_scheduled_post(scheduled_post.id)
    assert retried.publishing_status == "scheduled"
    assert retried.last_error is None
    assert retried.max_attempts > retried.attempt_count

    outcome = service.publish_scheduled_post(retried.id)
    assert outcome.publishing_status == "published"
    attempts = service.list_attempts(retried.id)
    assert [a.attempt_number for a in attempts] == [1, 2]


def test_retry_rejects_published_post(db_session: Session) -> None:
    make_account(db_session)
    draft = make_approved_draft(db_session)
    service = make_service(db_session, StubPublisher())
    outcome = service.publish_now(draft.id)

    with pytest.raises(PublishingStateError):
        service.retry_scheduled_post(outcome.scheduled_post_id)
