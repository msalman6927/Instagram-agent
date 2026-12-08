from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Any

from sqlalchemy import (
    JSON,
    Boolean,
    CheckConstraint,
    DateTime,
    ForeignKey,
    Index,
    Integer,
    LargeBinary,
    String,
    Text,
    UniqueConstraint,
    Uuid,
    func,
    true,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.database.base import Base


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


class ContentDraft(Base):
    __tablename__ = "content_drafts"

    id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    prompt: Mapped[str] = mapped_column(Text, nullable=False)
    research_summary: Mapped[str | None] = mapped_column(Text, nullable=True)
    research_sources: Mapped[list[Any]] = mapped_column(
        JSON, nullable=False, default=list
    )
    content_plan: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)
    image_url: Mapped[str | None] = mapped_column(String(2048), nullable=True)
    image_path: Mapped[str | None] = mapped_column(String(2048), nullable=True)
    image_prompt: Mapped[str | None] = mapped_column(Text, nullable=True)
    image_alt_text: Mapped[str | None] = mapped_column(Text, nullable=True)
    caption: Mapped[str | None] = mapped_column(Text, nullable=True)
    hashtags: Mapped[list[str] | None] = mapped_column(JSON, nullable=True)
    content_format: Mapped[str | None] = mapped_column(String(32), nullable=True)
    topic: Mapped[str | None] = mapped_column(String(255), nullable=True)
    thread_id: Mapped[str | None] = mapped_column(
        String(64), nullable=True, unique=True, index=True
    )
    content_hash: Mapped[str | None] = mapped_column(
        String(64), nullable=True, index=True
    )
    approved_content_hash: Mapped[str | None] = mapped_column(
        String(64), nullable=True
    )
    approved_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    approval_metadata: Mapped[dict[str, Any]] = mapped_column(
        JSON, nullable=False, default=dict
    )
    rejection_reason: Mapped[str | None] = mapped_column(Text, nullable=True)
    revision_count: Mapped[int] = mapped_column(
        Integer, nullable=False, default=0, server_default="0"
    )
    status: Mapped[str] = mapped_column(
        String(32), nullable=False, default="draft", index=True
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=utcnow,
        server_default=func.now(),
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=utcnow,
        onupdate=utcnow,
        server_default=func.now(),
    )

    scheduled_posts: Mapped[list[ScheduledPost]] = relationship(
        back_populates="draft",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )
    revisions: Mapped[list[DraftRevision]] = relationship(
        back_populates="draft",
        cascade="all, delete-orphan",
        passive_deletes=True,
        order_by="DraftRevision.revision_number",
    )
    approval_events: Mapped[list[ApprovalEvent]] = relationship(
        back_populates="draft",
        cascade="all, delete-orphan",
        passive_deletes=True,
        order_by="ApprovalEvent.created_at",
    )
    temporary_images: Mapped[list[TemporaryImage]] = relationship(
        back_populates="draft",
        passive_deletes=True,
    )

    def __repr__(self) -> str:
        return f"ContentDraft(id={self.id!r}, status={self.status!r})"


class DraftRevision(Base):
    __tablename__ = "draft_revisions"
    __table_args__ = (
        UniqueConstraint(
            "draft_id",
            "revision_number",
            name="uq_draft_revisions_draft_id_revision_number",
        ),
        CheckConstraint(
            "source IN ('generated', 'manual', 'revised')",
            name="source",
        ),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    draft_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("content_drafts.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    revision_number: Mapped[int] = mapped_column(Integer, nullable=False)
    caption: Mapped[str | None] = mapped_column(Text, nullable=True)
    hashtags: Mapped[list[str] | None] = mapped_column(JSON, nullable=True)
    image_url: Mapped[str | None] = mapped_column(String(2048), nullable=True)
    image_path: Mapped[str | None] = mapped_column(String(2048), nullable=True)
    image_prompt: Mapped[str | None] = mapped_column(Text, nullable=True)
    image_alt_text: Mapped[str | None] = mapped_column(Text, nullable=True)
    content_format: Mapped[str | None] = mapped_column(String(32), nullable=True)
    content_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    source: Mapped[str] = mapped_column(String(16), nullable=False, default="manual")
    change_note: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=utcnow,
        server_default=func.now(),
    )

    draft: Mapped[ContentDraft] = relationship(back_populates="revisions")

    def __repr__(self) -> str:
        return (
            f"DraftRevision(id={self.id!r}, draft_id={self.draft_id!r}, "
            f"revision_number={self.revision_number!r})"
        )


class ApprovalEvent(Base):
    __tablename__ = "approval_events"
    __table_args__ = (
        CheckConstraint(
            "action IN ('approved', 'rejected', 'approval_revoked')",
            name="action",
        ),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    draft_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("content_drafts.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    action: Mapped[str] = mapped_column(String(24), nullable=False)
    actor: Mapped[str | None] = mapped_column(String(255), nullable=True)
    reason: Mapped[str | None] = mapped_column(Text, nullable=True)
    content_hash: Mapped[str | None] = mapped_column(String(64), nullable=True)
    event_metadata: Mapped[dict[str, Any]] = mapped_column(
        JSON, nullable=False, default=dict
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=utcnow,
        server_default=func.now(),
    )

    draft: Mapped[ContentDraft] = relationship(back_populates="approval_events")

    def __repr__(self) -> str:
        return f"ApprovalEvent(id={self.id!r}, action={self.action!r})"


class User(Base):
    __tablename__ = "users"

    id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    email: Mapped[str] = mapped_column(
        String(320), nullable=False, unique=True, index=True
    )
    password_hash: Mapped[str] = mapped_column(String(255), nullable=False)
    full_name: Mapped[str | None] = mapped_column(String(255), nullable=True)
    is_active: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=True, server_default=true()
    )
    last_login_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=utcnow,
        server_default=func.now(),
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=utcnow,
        onupdate=utcnow,
        server_default=func.now(),
    )

    def __repr__(self) -> str:
        return f"User(id={self.id!r}, email={self.email!r})"


class MetaAccount(Base):
    __tablename__ = "meta_accounts"

    id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    ig_user_id: Mapped[str] = mapped_column(
        String(64), nullable=False, unique=True, index=True
    )
    username: Mapped[str | None] = mapped_column(String(255), nullable=True)
    account_type: Mapped[str | None] = mapped_column(String(32), nullable=True)
    access_token_encrypted: Mapped[str] = mapped_column(Text, nullable=False)
    token_expires_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    scopes: Mapped[list[str]] = mapped_column(JSON, nullable=False, default=list)
    connected_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=utcnow,
        server_default=func.now(),
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=utcnow,
        onupdate=utcnow,
        server_default=func.now(),
    )

    scheduled_posts: Mapped[list[ScheduledPost]] = relationship(
        back_populates="account",
        passive_deletes=True,
    )

    def __repr__(self) -> str:
        return f"MetaAccount(id={self.id!r}, ig_user_id={self.ig_user_id!r})"


class ScheduledPost(Base):
    __tablename__ = "scheduled_posts"
    __table_args__ = (
        CheckConstraint(
            "publishing_mode IN ('instant', 'scheduled')",
            name="publishing_mode",
        ),
        CheckConstraint(
            "approval_status IN ('pending', 'approved', 'rejected')",
            name="approval_status",
        ),
        CheckConstraint(
            "publishing_status IN "
            "('pending', 'scheduled', 'publishing', 'published', 'failed', "
            "'cancelled', 'uncertain')",
            name="publishing_status",
        ),
        Index(
            "ix_scheduled_posts_publishing_status_scheduled_at",
            "publishing_status",
            "scheduled_at",
        ),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    draft_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("content_drafts.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    account_id: Mapped[uuid.UUID | None] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("meta_accounts.id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )
    publishing_mode: Mapped[str] = mapped_column(
        String(16), nullable=False, default="instant"
    )
    scheduled_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True, index=True
    )
    approval_deadline: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    auto_publish_without_approval: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=False
    )
    approval_status: Mapped[str] = mapped_column(
        String(16), nullable=False, default="pending", index=True
    )
    publishing_status: Mapped[str] = mapped_column(
        String(16), nullable=False, default="pending", index=True
    )
    content_hash: Mapped[str | None] = mapped_column(String(64), nullable=True)
    idempotency_key: Mapped[str | None] = mapped_column(
        String(255), nullable=True, unique=True, index=True
    )
    lease_owner: Mapped[str | None] = mapped_column(String(255), nullable=True)
    lease_expires_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    attempt_count: Mapped[int] = mapped_column(
        Integer, nullable=False, default=0, server_default="0"
    )
    max_attempts: Mapped[int] = mapped_column(
        Integer, nullable=False, default=3, server_default="3"
    )
    last_error: Mapped[str | None] = mapped_column(Text, nullable=True)
    cancel_reason: Mapped[str | None] = mapped_column(Text, nullable=True)
    started_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    completed_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=utcnow,
        server_default=func.now(),
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=utcnow,
        onupdate=utcnow,
        server_default=func.now(),
    )

    draft: Mapped[ContentDraft] = relationship(back_populates="scheduled_posts")
    account: Mapped[MetaAccount | None] = relationship(
        back_populates="scheduled_posts"
    )
    publishing_logs: Mapped[list[PublishingLog]] = relationship(
        back_populates="scheduled_post",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )
    attempts: Mapped[list[PublishingAttempt]] = relationship(
        back_populates="scheduled_post",
        cascade="all, delete-orphan",
        passive_deletes=True,
        order_by="PublishingAttempt.attempt_number",
    )

    def __repr__(self) -> str:
        return (
            f"ScheduledPost(id={self.id!r}, "
            f"publishing_status={self.publishing_status!r})"
        )


class PublishingAttempt(Base):
    __tablename__ = "publishing_attempts"
    __table_args__ = (
        UniqueConstraint(
            "scheduled_post_id",
            "attempt_number",
            name="uq_publishing_attempts_scheduled_post_id_attempt_number",
        ),
        CheckConstraint(
            "status IN ('pending', 'succeeded', 'failed', 'uncertain')",
            name="status",
        ),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    scheduled_post_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("scheduled_posts.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    attempt_number: Mapped[int] = mapped_column(Integer, nullable=False)
    status: Mapped[str] = mapped_column(
        String(16), nullable=False, default="pending", index=True
    )
    idempotency_key: Mapped[str | None] = mapped_column(
        String(255), nullable=True, index=True
    )
    container_id: Mapped[str | None] = mapped_column(String(255), nullable=True)
    media_id: Mapped[str | None] = mapped_column(String(255), nullable=True)
    error_code: Mapped[str | None] = mapped_column(String(64), nullable=True)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    response_metadata: Mapped[dict[str, Any]] = mapped_column(
        JSON, nullable=False, default=dict
    )
    started_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=utcnow,
        server_default=func.now(),
    )
    finished_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )

    scheduled_post: Mapped[ScheduledPost] = relationship(
        back_populates="attempts"
    )
    publishing_logs: Mapped[list[PublishingLog]] = relationship(
        back_populates="attempt",
        passive_deletes=True,
    )

    def __repr__(self) -> str:
        return (
            f"PublishingAttempt(id={self.id!r}, "
            f"status={self.status!r}, attempt_number={self.attempt_number!r})"
        )


class PublishingLog(Base):
    __tablename__ = "publishing_logs"

    id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    scheduled_post_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("scheduled_posts.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    attempt_id: Mapped[uuid.UUID | None] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("publishing_attempts.id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )
    platform_post_id: Mapped[str | None] = mapped_column(String(255), nullable=True)
    status: Mapped[str] = mapped_column(
        String(50), nullable=False, default="pending", index=True
    )
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    published_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=utcnow,
        server_default=func.now(),
    )

    scheduled_post: Mapped[ScheduledPost] = relationship(
        back_populates="publishing_logs"
    )
    attempt: Mapped[PublishingAttempt | None] = relationship(
        back_populates="publishing_logs"
    )

    def __repr__(self) -> str:
        return f"PublishingLog(id={self.id!r}, status={self.status!r})"


class TemporaryImage(Base):
    __tablename__ = "temporary_images"
    __table_args__ = (
        CheckConstraint(
            "status IN ('active', 'deleted')",
            name="status",
        ),
        Index(
            "ix_temporary_images_status_cleanup_eligible_at",
            "status",
            "cleanup_eligible_at",
        ),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    draft_id: Mapped[uuid.UUID | None] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("content_drafts.id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )
    reference_id: Mapped[str | None] = mapped_column(
        String(128), nullable=True, index=True
    )
    path: Mapped[str] = mapped_column(
        String(512), nullable=False, unique=True, index=True
    )
    token_hash: Mapped[str] = mapped_column(
        String(64), nullable=False, unique=True, index=True
    )
    image_data: Mapped[bytes | None] = mapped_column(
        LargeBinary, nullable=True
    )
    mime_type: Mapped[str] = mapped_column(String(64), nullable=False)
    size_bytes: Mapped[int] = mapped_column(Integer, nullable=False)
    status: Mapped[str] = mapped_column(
        String(16), nullable=False, default="active", index=True
    )
    cleanup_eligible_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    cleanup_reason: Mapped[str | None] = mapped_column(
        String(32), nullable=True
    )
    cleanup_attempts: Mapped[int] = mapped_column(
        Integer, nullable=False, default=0, server_default="0"
    )
    last_cleanup_error: Mapped[str | None] = mapped_column(
        Text, nullable=True
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=utcnow,
        server_default=func.now(),
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=utcnow,
        onupdate=utcnow,
        server_default=func.now(),
    )
    deleted_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )

    draft: Mapped[ContentDraft | None] = relationship(
        back_populates="temporary_images"
    )

    def __repr__(self) -> str:
        return (
            f"TemporaryImage(id={self.id!r}, status={self.status!r}, "
            f"draft_id={self.draft_id!r})"
        )


class ChatMessage(Base):
    __tablename__ = "chat_messages"
    __table_args__ = (
        CheckConstraint("role IN ('user', 'assistant')", name="role"),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    conversation_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True), nullable=False, index=True
    )
    role: Mapped[str] = mapped_column(String(16), nullable=False)
    message: Mapped[str] = mapped_column(Text, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=utcnow,
        server_default=func.now(),
    )

    def __repr__(self) -> str:
        return f"ChatMessage(id={self.id!r}, role={self.role!r})"
