from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from uuid import UUID

from sqlalchemy import or_, select
from sqlalchemy.orm import Session

from app.core.config import settings
from app.database.models import (
    ContentDraft,
    ScheduledPost,
    TemporaryImage,
    utcnow,
)

ACTIVE_PUBLISHING_STATUSES = {
    "pending",
    "scheduled",
    "publishing",
    "uncertain",
}


@dataclass(frozen=True)
class ImageCleanupResult:
    scanned: int = 0
    deleted: int = 0
    retained: int = 0
    failed: int = 0
    errors: tuple[str, ...] = ()


def _as_utc(value: datetime | None) -> datetime | None:
    if value is None:
        return None
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


def associate_images_with_draft(
    db: Session,
    draft_id: UUID,
    *,
    reference_id: str | None = None,
    current_path: str | None = None,
) -> int:
    now = utcnow()
    conditions = [TemporaryImage.draft_id == draft_id]
    if reference_id:
        conditions.append(TemporaryImage.reference_id == str(reference_id))
    images = db.scalars(
        select(TemporaryImage).where(
            TemporaryImage.status == "active",
            or_(*conditions),
        )
    ).all()

    grace_seconds = settings.temporary_image_replaced_grace_seconds
    for image in images:
        image.draft_id = draft_id
        image.updated_at = now
        if current_path and image.path != current_path:
            image.cleanup_eligible_at = now + timedelta(
                seconds=grace_seconds
            )
            image.cleanup_reason = "replaced"
        elif current_path and image.path == current_path:
            image.cleanup_eligible_at = None
            image.cleanup_reason = None
    return len(images)


def mark_draft_images_for_cleanup(
    db: Session,
    draft_id: UUID,
    *,
    delay_seconds: int,
    reason: str,
) -> int:
    now = utcnow()
    images = db.scalars(
        select(TemporaryImage).where(
            TemporaryImage.draft_id == draft_id,
            TemporaryImage.status == "active",
            TemporaryImage.image_data.is_not(None),
        )
    ).all()
    for image in images:
        image.cleanup_eligible_at = now + timedelta(seconds=delay_seconds)
        image.cleanup_reason = reason
        image.updated_at = now
    return len(images)


def retain_current_image(db: Session, draft: ContentDraft) -> int:
    if not draft.image_path:
        return 0
    now = utcnow()
    images = db.scalars(
        select(TemporaryImage).where(
            TemporaryImage.draft_id == draft.id,
            TemporaryImage.path == draft.image_path,
            TemporaryImage.status == "active",
        )
    ).all()
    for image in images:
        image.cleanup_eligible_at = None
        image.cleanup_reason = None
        image.updated_at = now
    return len(images)


def _find_draft_for_image(
    db: Session,
    image: TemporaryImage,
) -> ContentDraft | None:
    if image.draft_id is not None:
        draft = db.get(ContentDraft, image.draft_id)
        if draft is not None:
            return draft
    if image.path:
        return db.scalar(
            select(ContentDraft)
            .where(ContentDraft.image_path == image.path)
            .limit(1)
        )
    return None


def _is_current_image(image: TemporaryImage, draft: ContentDraft) -> bool:
    return bool(image.path and draft.image_path == image.path)


def _can_delete_image(
    db: Session,
    image: TemporaryImage,
    *,
    now: datetime,
    published_grace_seconds: int,
    draft_ttl_seconds: int,
    orphan_ttl_seconds: int,
) -> bool:
    draft = _find_draft_for_image(db, image)
    if draft is None:
        created_at = _as_utc(image.created_at)
        if created_at is None:
            return False
        return created_at <= now - timedelta(seconds=orphan_ttl_seconds)

    posts = list(
        db.scalars(
            select(ScheduledPost).where(ScheduledPost.draft_id == draft.id)
        ).all()
    )
    statuses = {post.publishing_status for post in posts}
    if statuses & ACTIVE_PUBLISHING_STATUSES:
        return False
    if "failed" in statuses:
        return False

    published_posts = [
        post for post in posts if post.publishing_status == "published"
    ]
    if published_posts:
        completed_values = [
            _as_utc(post.completed_at or post.updated_at or post.created_at)
            for post in published_posts
        ]
        completed_values = [value for value in completed_values if value]
        if not completed_values:
            return False
        return max(completed_values) <= now - timedelta(
            seconds=published_grace_seconds
        )

    eligible_at = _as_utc(image.cleanup_eligible_at)
    created_at = _as_utc(image.created_at) or now
    is_current = _is_current_image(image, draft)

    if draft.status == "rejected":
        if eligible_at is not None:
            return eligible_at <= now
        return created_at <= now - timedelta(seconds=draft_ttl_seconds)

    if draft.status == "draft":
        if not is_current and eligible_at is not None:
            return eligible_at <= now
        if eligible_at is not None and eligible_at > now:
            return False
        return created_at <= now - timedelta(seconds=draft_ttl_seconds)

    if draft.status in {"pending_approval", "approved"}:
        if not is_current and eligible_at is not None:
            return eligible_at <= now
        return False

    return False


def cleanup_temporary_images(
    db: Session,
    *,
    now: datetime | None = None,
    batch_size: int | None = None,
    published_grace_seconds: int | None = None,
    draft_ttl_seconds: int | None = None,
    orphan_ttl_seconds: int | None = None,
) -> ImageCleanupResult:
    now = _as_utc(now) or utcnow()
    batch_size = batch_size or settings.temporary_image_cleanup_batch_size
    published_grace_seconds = (
        settings.temporary_image_published_grace_seconds
        if published_grace_seconds is None
        else published_grace_seconds
    )
    draft_ttl_seconds = (
        settings.temporary_image_draft_ttl_seconds
        if draft_ttl_seconds is None
        else draft_ttl_seconds
    )
    orphan_ttl_seconds = (
        settings.temporary_image_orphan_ttl_seconds
        if orphan_ttl_seconds is None
        else orphan_ttl_seconds
    )

    scan_threshold = now - timedelta(
        seconds=min(draft_ttl_seconds, orphan_ttl_seconds)
    )
    statement = (
        select(TemporaryImage)
        .where(
            TemporaryImage.status == "active",
            TemporaryImage.image_data.is_not(None),
            or_(
                TemporaryImage.cleanup_eligible_at <= now,
                TemporaryImage.created_at <= scan_threshold,
            ),
        )
        .order_by(TemporaryImage.created_at)
        .limit(batch_size)
    )
    if db.bind is not None and db.bind.dialect.name == "postgresql":
        statement = statement.with_for_update(skip_locked=True)

    images = list(db.scalars(statement).all())
    deleted = 0
    retained = 0
    failed = 0
    errors: list[str] = []

    for image in images:
        try:
            if _can_delete_image(
                db,
                image,
                now=now,
                published_grace_seconds=published_grace_seconds,
                draft_ttl_seconds=draft_ttl_seconds,
                orphan_ttl_seconds=orphan_ttl_seconds,
            ):
                image.image_data = None
                image.status = "deleted"
                image.deleted_at = now
                image.cleanup_eligible_at = None
                image.updated_at = now
                image.last_cleanup_error = None
                deleted += 1
            else:
                retained += 1
                eligible_at = _as_utc(image.cleanup_eligible_at)
                if eligible_at is not None and eligible_at <= now:
                    image.cleanup_eligible_at = None
                    image.cleanup_reason = None
                    image.updated_at = now
        except Exception as exc:
            failed += 1
            image.cleanup_attempts = (image.cleanup_attempts or 0) + 1
            image.last_cleanup_error = type(exc).__name__
            errors.append(f"{image.id}:{type(exc).__name__}")

    db.commit()
    return ImageCleanupResult(
        scanned=len(images),
        deleted=deleted,
        retained=retained,
        failed=failed,
        errors=tuple(errors),
    )
