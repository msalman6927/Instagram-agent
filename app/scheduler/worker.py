from __future__ import annotations

import argparse
import logging
import time
from collections.abc import Callable
from datetime import datetime, timedelta, timezone
from typing import Any
from uuid import UUID, uuid4

from sqlalchemy import or_, select, update
from sqlalchemy.orm import Session

from app.core.config import settings
from app.database.models import ScheduledPost
from app.database.session import get_session_factory
from app.services.instagram_publisher import (
    PublishingError,
    PublishingService,
    PublishingUncertainError,
)
from app.services.temporary_images import (
    ImageCleanupResult,
    cleanup_temporary_images,
)

logger = logging.getLogger(__name__)

PublishingServiceFactory = Callable[[Session], PublishingService]


def _claim_expired_leases(session: Session, now: datetime) -> int:
    result = session.execute(
        update(ScheduledPost)
        .where(
            ScheduledPost.publishing_status == "publishing",
            ScheduledPost.lease_expires_at.is_not(None),
            ScheduledPost.lease_expires_at < now,
        )
        .values(
            publishing_status="uncertain",
            last_error=(
                "Publishing worker lease expired; manual review is required."
            ),
            lease_owner=None,
            lease_expires_at=None,
            completed_at=now,
        )
    )
    session.commit()
    return int(result.rowcount or 0)


def claim_due_posts(
    session: Session,
    *,
    now: datetime | None = None,
    batch_size: int | None = None,
    worker_id: str | None = None,
    lease_seconds: int | None = None,
) -> list[UUID]:
    now = now or datetime.now(timezone.utc)
    batch_size = batch_size or settings.scheduler_batch_size
    lease_seconds = lease_seconds or settings.scheduler_lease_seconds
    worker_id = worker_id or f"worker-{uuid4()}"

    _claim_expired_leases(session, now)

    statement = (
        select(ScheduledPost)
        .where(
            ScheduledPost.publishing_status.in_(("scheduled", "pending")),
            ScheduledPost.scheduled_at.is_not(None),
            ScheduledPost.scheduled_at <= now,
            or_(
                ScheduledPost.lease_expires_at.is_(None),
                ScheduledPost.lease_expires_at < now,
            ),
        )
        .order_by(ScheduledPost.scheduled_at)
        .limit(batch_size)
    )
    if session.bind is not None and session.bind.dialect.name == "postgresql":
        statement = statement.with_for_update(skip_locked=True)

    posts = list(session.scalars(statement).all())
    claimed_ids: list[UUID] = []
    lease_expires_at = now + timedelta(seconds=lease_seconds)
    for post in posts:
        post.lease_owner = worker_id
        post.lease_expires_at = lease_expires_at
        claimed_ids.append(post.id)
    session.commit()
    return claimed_ids


def process_due_posts(
    session_factory: Callable[[], Session] | None = None,
    *,
    publishing_service_factory: PublishingServiceFactory | None = None,
    now: datetime | None = None,
    batch_size: int | None = None,
    worker_id: str | None = None,
    cleanup_images: bool = True,
) -> dict[str, Any]:
    session_factory = session_factory or get_session_factory()
    service_factory = publishing_service_factory or (
        lambda db: PublishingService(db)
    )
    worker_id = worker_id or f"worker-{uuid4()}"
    now = now or datetime.now(timezone.utc)
    cleanup_result = ImageCleanupResult()

    with session_factory() as session:
        if cleanup_images:
            try:
                cleanup_result = cleanup_temporary_images(session, now=now)
            except Exception as exc:
                session.rollback()
                logger.error(
                    "Image cleanup cycle failed: %s",
                    type(exc).__name__,
                )
        claimed_ids = claim_due_posts(
            session,
            now=now,
            batch_size=batch_size,
            worker_id=worker_id,
        )

    published: list[str] = []
    failed: list[str] = []
    uncertain: list[str] = []
    for scheduled_post_id in claimed_ids:
        with session_factory() as session:
            service: PublishingService | None = None
            try:
                service = service_factory(session)
                outcome = service.publish_scheduled_post(
                    scheduled_post_id,
                    worker_id=worker_id,
                )
                published.append(str(outcome.scheduled_post_id))
            except PublishingUncertainError as exc:
                logger.error(
                    "Scheduled post %s is uncertain: %s",
                    scheduled_post_id,
                    type(exc).__name__,
                )
                uncertain.append(str(scheduled_post_id))
            except PublishingError as exc:
                logger.error(
                    "Scheduled post %s failed: %s",
                    scheduled_post_id,
                    type(exc).__name__,
                )
                failed.append(str(scheduled_post_id))
            except Exception as exc:
                logger.error(
                    "Unexpected worker failure for %s: %s",
                    scheduled_post_id,
                    type(exc).__name__,
                )
                failed.append(str(scheduled_post_id))
            finally:
                close = getattr(service, "close", None)
                if callable(close):
                    try:
                        close()
                    except Exception:
                        logger.debug(
                            "Failed to close a publishing service client."
                        )

    return {
        "claimed": [str(value) for value in claimed_ids],
        "published": published,
        "failed": failed,
        "uncertain": uncertain,
        "images_scanned": cleanup_result.scanned,
        "images_deleted": cleanup_result.deleted,
        "images_retained": cleanup_result.retained,
        "image_cleanup_failed": cleanup_result.failed,
    }


def run_worker(
    *,
    once: bool = False,
    poll_interval_seconds: float | None = None,
) -> None:
    interval = (
        settings.scheduler_poll_interval_seconds
        if poll_interval_seconds is None
        else poll_interval_seconds
    )
    logger.info("Scheduler worker starting (once=%s).", once)
    while True:
        try:
            result = process_due_posts()
        except Exception as exc:
            logger.error(
                "Scheduler cycle failed: %s",
                type(exc).__name__,
            )
        else:
            if result["claimed"]:
                logger.info(
                    "Scheduler cycle claimed=%s published=%s failed=%s "
                    "uncertain=%s",
                    len(result["claimed"]),
                    len(result["published"]),
                    len(result["failed"]),
                    len(result["uncertain"]),
                )
            if result["images_deleted"]:
                logger.info(
                    "Temporary image cleanup deleted=%s scanned=%s",
                    result["images_deleted"],
                    result["images_scanned"],
                )
        if once:
            return
        time.sleep(interval)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the Instagram scheduled publishing worker.",
    )
    parser.add_argument(
        "--once",
        action="store_true",
        help="Process one batch and exit.",
    )
    parser.add_argument(
        "--poll-interval",
        type=float,
        default=None,
        help="Override SCHEDULER_POLL_INTERVAL_SECONDS.",
    )
    args = parser.parse_args()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )
    run_worker(
        once=args.once,
        poll_interval_seconds=args.poll_interval,
    )


if __name__ == "__main__":
    main()
