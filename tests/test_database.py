import uuid
from datetime import datetime, timedelta, timezone

import pytest
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.core.config import settings
from app.database.models import (
    ChatMessage,
    ContentDraft,
    PublishingLog,
    ScheduledPost,
)
from app.database.session import (
    DatabaseConfigurationError,
    get_engine,
    get_session_factory,
    prepare_database_url,
)


def test_prepare_database_url_adds_psycopg_driver_and_neon_ssl() -> None:
    prepared = prepare_database_url(
        "postgresql://user:secret@ep-example.neon.tech/neondb"
    )

    assert prepared.startswith("postgresql+psycopg://")
    assert "sslmode=require" in prepared


def test_prepare_database_url_preserves_existing_ssl_mode() -> None:
    prepared = prepare_database_url(
        "postgresql://user:secret@db.example.com/neondb?sslmode=verify-full"
    )

    assert prepared.startswith("postgresql+psycopg://")
    assert prepared.count("sslmode=") == 1
    assert "sslmode=verify-full" in prepared


def test_prepare_database_url_leaves_sqlite_urls_unchanged(tmp_path) -> None:
    url = f"sqlite:///{tmp_path / 'example.db'}"

    assert prepare_database_url(url) == url


def test_engine_and_session_factory_use_configured_url(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    database_url = f"sqlite:///{tmp_path / 'configured.db'}"
    monkeypatch.setattr(settings, "database_url", database_url)
    get_engine.cache_clear()
    get_session_factory.cache_clear()

    try:
        engine = get_engine()
        session_factory = get_session_factory()

        assert engine.url.drivername == "sqlite"
        with session_factory() as session:
            assert session.get_bind() is engine
    finally:
        get_engine.cache_clear()
        get_session_factory.cache_clear()


def test_get_engine_requires_database_url(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "database_url", None)
    get_engine.cache_clear()
    get_session_factory.cache_clear()

    try:
        with pytest.raises(DatabaseConfigurationError):
            get_engine()
    finally:
        get_engine.cache_clear()
        get_session_factory.cache_clear()


def test_create_draft_scheduled_post_and_publishing_log(db_session: Session) -> None:
    scheduled_at = datetime.now(timezone.utc) + timedelta(hours=2)
    draft = ContentDraft(
        prompt="Create an Instagram post about AI tools for students.",
        research_summary="A short research summary.",
        research_sources=[{"title": "Example", "url": "https://example.com"}],
        status="draft",
    )
    scheduled_post = ScheduledPost(
        draft=draft,
        publishing_mode="scheduled",
        scheduled_at=scheduled_at,
        approval_deadline=scheduled_at - timedelta(hours=1),
        auto_publish_without_approval=False,
    )
    publishing_log = PublishingLog(
        scheduled_post=scheduled_post,
        status="published",
        platform_post_id="17800000000000000",
        published_at=scheduled_at,
    )

    db_session.add(draft)
    db_session.commit()

    assert draft.id is not None
    assert scheduled_post.id is not None
    assert publishing_log.id is not None
    assert draft.created_at is not None
    assert draft.updated_at is not None


def test_retrieving_records_and_relationships(db_session: Session) -> None:
    conversation_id = uuid.uuid4()
    draft = ContentDraft(prompt="Draft for relationship test.", status="draft")
    scheduled_post = ScheduledPost(draft=draft, publishing_mode="instant")
    publishing_log = PublishingLog(scheduled_post=scheduled_post, status="failed")
    chat_message = ChatMessage(
        conversation_id=conversation_id,
        role="user",
        message="Create a post about AI.",
    )

    db_session.add_all([draft, chat_message])
    db_session.commit()
    db_session.expire_all()

    stored_draft = db_session.scalar(
        select(ContentDraft).where(ContentDraft.id == draft.id)
    )
    stored_post = db_session.scalar(
        select(ScheduledPost).where(ScheduledPost.id == scheduled_post.id)
    )
    stored_log = db_session.scalar(
        select(PublishingLog).where(PublishingLog.id == publishing_log.id)
    )
    stored_message = db_session.scalar(
        select(ChatMessage).where(ChatMessage.conversation_id == conversation_id)
    )

    assert stored_draft is not None
    assert stored_post is not None
    assert stored_log is not None
    assert stored_message is not None
    assert stored_post.draft.id == stored_draft.id
    assert stored_log.scheduled_post.id == stored_post.id
    assert stored_draft.scheduled_posts[0].id == stored_post.id
    assert stored_post.publishing_logs[0].id == stored_log.id
    assert stored_message.role == "user"


def test_scheduled_post_requires_existing_draft(db_session: Session) -> None:
    orphan_post = ScheduledPost(
        draft_id=uuid.uuid4(),
        publishing_mode="instant",
    )
    db_session.add(orphan_post)

    with pytest.raises(IntegrityError):
        db_session.commit()

    db_session.rollback()


def test_relationship_cascade_deletes_dependent_records(db_session: Session) -> None:
    draft = ContentDraft(prompt="Draft to delete.", status="draft")
    scheduled_post = ScheduledPost(draft=draft, publishing_mode="instant")
    db_session.add(draft)
    db_session.commit()

    scheduled_post_id = scheduled_post.id
    db_session.delete(draft)
    db_session.commit()
    db_session.expire_all()

    assert db_session.get(ScheduledPost, scheduled_post_id) is None


def test_utc_defaults_are_applied(db_session: Session) -> None:
    before = datetime.now(timezone.utc).replace(tzinfo=None)
    draft = ContentDraft(prompt="UTC timestamp test.", status="draft")
    db_session.add(draft)
    db_session.commit()

    after = datetime.now(timezone.utc).replace(tzinfo=None)
    created_at = draft.created_at.replace(tzinfo=None)

    assert before <= created_at <= after
