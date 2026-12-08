from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any
from uuid import UUID, uuid4

import httpx
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.core.config import settings
from app.database.models import (
    ContentDraft,
    MetaAccount,
    PublishingAttempt,
    PublishingLog,
    ScheduledPost,
    utcnow,
)
from app.services.draft_service import (
    DraftStateError,
    ensure_content_hash,
    is_approval_valid,
)
from app.services.meta_auth import (
    MetaAuthService,
    MetaError,
    get_meta_auth_service,
)
from app.services.storage import is_public_https_url
from app.services.temporary_images import (
    mark_draft_images_for_cleanup,
    retain_current_image,
)

logger = logging.getLogger(__name__)

RATE_LIMIT_CODES = {4, 17, 32, 613}
TOKEN_ERROR_CODES = {190, 102}
INSTAGRAM_CAPTION_MAX_LENGTH = 2200


class PublishingError(RuntimeError):
    http_status = 502
    public_message = "Instagram publishing failed."


class PublishingNotFoundError(PublishingError):
    http_status = 404
    public_message = "Scheduled post not found."


class PublishingValidationError(PublishingError):
    http_status = 422
    public_message = "Draft is not ready for publishing."


class PublishingApprovalError(PublishingError):
    http_status = 409
    public_message = "Draft is not approved for publishing."


class PublishingStateError(PublishingError):
    http_status = 409
    public_message = "Scheduled post cannot be published in its current state."


class PublishingConfigurationError(PublishingError):
    http_status = 503
    public_message = "Instagram publishing is not configured."


class PublishingTransientError(PublishingError):
    http_status = 503
    public_message = "Instagram publishing temporarily failed."
    retryable = True


class PublishingPermanentError(PublishingError):
    http_status = 502
    public_message = "Instagram rejected the publishing request."
    retryable = False


class PublishingUncertainError(PublishingError):
    http_status = 503
    public_message = (
        "Instagram publishing outcome is uncertain. Manual review is required."
    )
    retryable = False


@dataclass(frozen=True)
class PublishOutcome:
    scheduled_post_id: UUID
    publishing_status: str
    media_id: str | None = None
    container_id: str | None = None
    message: str | None = None


class InstagramAPIClient:
    def __init__(
        self,
        api_version: str | None = None,
        graph_host: str | None = None,
        client: httpx.Client | None = None,
        poll_interval_seconds: float | None = None,
        poll_attempts: int | None = None,
    ) -> None:
        self.api_version = api_version or settings.meta_api_version
        self.graph_host = graph_host or settings.meta_graph_host
        self._client = client
        self._owns_client = client is None
        self.poll_interval_seconds = (
            settings.meta_publish_poll_interval_seconds
            if poll_interval_seconds is None
            else poll_interval_seconds
        )
        self.poll_attempts = (
            settings.meta_publish_poll_attempts
            if poll_attempts is None
            else poll_attempts
        )

    def _get_client(self) -> httpx.Client:
        if self._client is None:
            self._client = httpx.Client(timeout=60.0)
        return self._client

    def _url(self, path: str) -> str:
        return (
            f"https://{self.graph_host}/{self.api_version}/"
            f"{path.lstrip('/')}"
        )

    @staticmethod
    def _error_code(payload: Any) -> int | None:
        if not isinstance(payload, dict):
            return None
        error = payload.get("error")
        if not isinstance(error, dict):
            return None
        code = error.get("code")
        if isinstance(code, (int, float)):
            return int(code)
        if isinstance(code, str) and code.isdigit():
            return int(code)
        return None

    @staticmethod
    def _error_message(payload: Any) -> str:
        if isinstance(payload, dict):
            error = payload.get("error")
            if isinstance(error, dict) and error.get("message"):
                return str(error["message"])
        return "Instagram API request failed."

    def _request(
        self,
        method: str,
        path: str,
        *,
        data: dict[str, Any] | None = None,
        params: dict[str, Any] | None = None,
        uncertain_on_network: bool,
    ) -> dict[str, Any]:
        try:
            response = self._get_client().request(
                method,
                self._url(path),
                data=data,
                params=params,
            )
        except (httpx.TimeoutException, httpx.HTTPError) as exc:
            logger.error("Instagram API network failure: %s", type(exc).__name__)
            if uncertain_on_network:
                raise PublishingUncertainError() from exc
            raise PublishingTransientError() from exc

        try:
            payload = response.json()
        except ValueError as exc:
            if uncertain_on_network:
                raise PublishingUncertainError() from exc
            raise PublishingPermanentError() from exc

        code = self._error_code(payload)
        if response.status_code >= 400 or code is not None:
            message = self._error_message(payload)
            logger.error(
                "Instagram API error status=%s code=%s",
                response.status_code,
                code,
            )
            if code in TOKEN_ERROR_CODES:
                raise PublishingConfigurationError(
                    "The stored Instagram access token is invalid or expired."
                )
            if response.status_code == 429 or code in RATE_LIMIT_CODES:
                raise PublishingTransientError(message)
            if response.status_code >= 500 and uncertain_on_network:
                raise PublishingUncertainError()
            if response.status_code >= 500:
                raise PublishingTransientError(message)
            raise PublishingPermanentError(message)

        if not isinstance(payload, dict):
            if uncertain_on_network:
                raise PublishingUncertainError()
            raise PublishingPermanentError("Instagram returned an invalid response.")
        return payload

    def get_publishing_limit(
        self,
        ig_user_id: str,
        access_token: str,
    ) -> dict[str, Any]:
        return self._request(
            "GET",
            f"{ig_user_id}/content_publishing_limit",
            params={"fields": "quota_usage,config", "access_token": access_token},
            uncertain_on_network=False,
        )

    def create_container(
        self,
        ig_user_id: str,
        access_token: str,
        image_url: str,
        caption: str,
    ) -> str:
        payload = self._request(
            "POST",
            f"{ig_user_id}/media",
            data={
                "image_url": image_url,
                "caption": caption,
                "access_token": access_token,
            },
            uncertain_on_network=True,
        )
        container_id = payload.get("id")
        if not container_id:
            raise PublishingPermanentError(
                "Instagram did not return a media container ID."
            )
        return str(container_id)

    def get_container_status(
        self,
        container_id: str,
        access_token: str,
    ) -> str:
        payload = self._request(
            "GET",
            container_id,
            params={"fields": "status_code", "access_token": access_token},
            uncertain_on_network=False,
        )
        status = payload.get("status_code")
        return str(status or "UNKNOWN").upper()

    def wait_for_container(
        self,
        container_id: str,
        access_token: str,
    ) -> str:
        last_status = "UNKNOWN"
        for attempt in range(self.poll_attempts):
            last_status = self.get_container_status(container_id, access_token)
            if last_status == "FINISHED":
                return last_status
            if last_status in {"ERROR", "EXPIRED"}:
                raise PublishingPermanentError(
                    f"Instagram media container ended with status {last_status}."
                )
            if attempt < self.poll_attempts - 1:
                time.sleep(self.poll_interval_seconds)
        raise PublishingTransientError(
            f"Instagram media container is still {last_status}."
        )

    def publish_container(
        self,
        ig_user_id: str,
        access_token: str,
        container_id: str,
    ) -> str:
        payload = self._request(
            "POST",
            f"{ig_user_id}/media_publish",
            data={
                "creation_id": container_id,
                "access_token": access_token,
            },
            uncertain_on_network=True,
        )
        media_id = payload.get("id")
        if not media_id:
            raise PublishingUncertainError(
                "Instagram did not return a published media ID."
            )
        return str(media_id)

    def close(self) -> None:
        if self._client is None or not self._owns_client:
            return
        try:
            self._client.close()
        except Exception:
            logger.debug("Failed to close Instagram HTTP client.")
        self._client = None


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _as_utc(value: datetime | None) -> datetime | None:
    if value is None:
        return None
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


ERROR_DETAIL_MAX_LENGTH = 1000


def _error_detail(error: PublishingError) -> str:
    """Public message plus Meta's specific reason, when one is available."""
    public = error.public_message
    specific = str(error).strip()
    if specific and specific != public:
        detail = f"{public} {specific}"
    else:
        detail = public
    return detail[:ERROR_DETAIL_MAX_LENGTH]


def build_full_caption(draft: ContentDraft) -> str:
    caption = (draft.caption or "").strip()
    hashtags = " ".join(draft.hashtags or [])
    return f"{caption}\n\n{hashtags}".strip()


def validate_caption_length(draft: ContentDraft) -> None:
    if len(build_full_caption(draft)) > INSTAGRAM_CAPTION_MAX_LENGTH:
        raise PublishingValidationError(
            "Caption and hashtags must be at most "
            f"{INSTAGRAM_CAPTION_MAX_LENGTH} characters combined."
        )


def build_idempotency_key(draft: ContentDraft) -> str:
    content_hash = ensure_content_hash(draft)
    return f"draft:{draft.id}:{content_hash}"


class PublishingService:
    def __init__(
        self,
        db: Session,
        *,
        publisher: InstagramAPIClient | None = None,
        meta_auth: MetaAuthService | None = None,
    ) -> None:
        self.db = db
        self.publisher = publisher or InstagramAPIClient()
        self.meta_auth = meta_auth or get_meta_auth_service()

    def _find_account(self, scheduled_post: ScheduledPost) -> MetaAccount:
        if scheduled_post.account is not None:
            return scheduled_post.account
        account = self.db.scalar(
            select(MetaAccount)
            .order_by(MetaAccount.connected_at.desc())
            .limit(1)
        )
        if account is None:
            raise PublishingConfigurationError(
                "No Instagram account is connected."
            )
        scheduled_post.account_id = account.id
        return account

    def _validate_for_publish(
        self,
        scheduled_post: ScheduledPost,
        *,
        now: datetime,
        ignore_schedule_time: bool,
    ) -> ContentDraft:
        if scheduled_post.publishing_status == "published":
            raise PublishingStateError("Scheduled post has already been published.")
        if scheduled_post.publishing_status == "uncertain":
            raise PublishingUncertainError()
        if scheduled_post.publishing_status == "publishing":
            raise PublishingStateError(
                "Scheduled post is already being published."
            )
        if scheduled_post.publishing_status == "cancelled":
            raise PublishingStateError("Scheduled post was cancelled.")
        if scheduled_post.approval_status != "approved":
            raise PublishingApprovalError()

        draft = scheduled_post.draft
        if draft is None:
            raise PublishingStateError("Scheduled post has no draft.")
        if not is_approval_valid(draft):
            raise PublishingApprovalError(
                "Draft approval is missing or no longer matches its content."
            )

        current_hash = ensure_content_hash(draft)
        if scheduled_post.content_hash and scheduled_post.content_hash != current_hash:
            raise PublishingApprovalError(
                "Draft content changed after it was scheduled."
            )
        if (
            not ignore_schedule_time
            and scheduled_post.scheduled_at is not None
        ):
            scheduled_at = _as_utc(scheduled_post.scheduled_at)
            if scheduled_at is not None and scheduled_at > now:
                raise PublishingStateError(
                    "Scheduled post is not due yet."
                )
        if not is_public_https_url(draft.image_url):
            raise PublishingValidationError(
                "Draft image URL must be a public HTTPS URL before publishing."
            )
        validate_caption_length(draft)
        return draft

    def _get_scheduled_post(
        self,
        scheduled_post_id: UUID,
        *,
        for_update: bool,
    ) -> ScheduledPost:
        statement = select(ScheduledPost).where(
            ScheduledPost.id == scheduled_post_id
        )
        if for_update:
            statement = statement.with_for_update()
        scheduled_post = self.db.scalar(statement)
        if scheduled_post is None:
            raise PublishingNotFoundError()
        return scheduled_post

    def publish_scheduled_post(
        self,
        scheduled_post_id: UUID,
        *,
        ignore_schedule_time: bool = False,
        worker_id: str | None = None,
    ) -> PublishOutcome:
        self.db.rollback()
        scheduled_post = self._get_scheduled_post(
            scheduled_post_id,
            for_update=True,
        )
        now = _utcnow()
        if scheduled_post.publishing_status == "published":
            media_id = self._latest_media_id(scheduled_post)
            return PublishOutcome(
                scheduled_post_id=scheduled_post.id,
                publishing_status="published",
                media_id=media_id,
                message="Scheduled post has already been published.",
            )

        try:
            draft = self._validate_for_publish(
                scheduled_post,
                now=now,
                ignore_schedule_time=ignore_schedule_time,
            )
        except (PublishingApprovalError, PublishingValidationError) as exc:
            scheduled_post.publishing_status = "failed"
            scheduled_post.last_error = exc.public_message
            scheduled_post.completed_at = utcnow()
            scheduled_post.lease_owner = None
            scheduled_post.lease_expires_at = None
            self.db.commit()
            raise

        try:
            account = self._find_account(scheduled_post)
            access_token = self.meta_auth.get_access_token(account)
        except MetaError as exc:
            configuration_error = PublishingConfigurationError(
                "The stored Instagram access token is unavailable."
            )
            scheduled_post.publishing_status = "failed"
            scheduled_post.last_error = configuration_error.public_message
            scheduled_post.completed_at = utcnow()
            scheduled_post.lease_owner = None
            scheduled_post.lease_expires_at = None
            self.db.commit()
            raise configuration_error from exc
        except PublishingError as exc:
            # e.g. no Instagram account connected. Without marking the post
            # failed, the worker would re-claim it every cycle forever.
            scheduled_post.publishing_status = "failed"
            scheduled_post.last_error = _error_detail(exc)
            scheduled_post.completed_at = utcnow()
            scheduled_post.lease_owner = None
            scheduled_post.lease_expires_at = None
            self.db.commit()
            raise

        if scheduled_post.attempt_count >= scheduled_post.max_attempts:
            scheduled_post.publishing_status = "failed"
            scheduled_post.last_error = "Maximum publishing attempts reached."
            scheduled_post.completed_at = utcnow()
            scheduled_post.lease_owner = None
            scheduled_post.lease_expires_at = None
            self.db.commit()
            raise PublishingStateError(
                "Maximum publishing attempts reached."
            )

        idempotency_key = (
            scheduled_post.idempotency_key or build_idempotency_key(draft)
        )
        scheduled_post.content_hash = ensure_content_hash(draft)
        scheduled_post.idempotency_key = idempotency_key
        scheduled_post.publishing_status = "publishing"
        scheduled_post.attempt_count = (scheduled_post.attempt_count or 0) + 1
        scheduled_post.lease_owner = worker_id or "api"
        scheduled_post.lease_expires_at = now.replace(
            microsecond=0
        ) + timedelta(seconds=settings.scheduler_lease_seconds)
        if scheduled_post.started_at is None:
            scheduled_post.started_at = now
        scheduled_post.last_error = None

        attempt = PublishingAttempt(
            scheduled_post_id=scheduled_post.id,
            attempt_number=scheduled_post.attempt_count,
            status="pending",
            idempotency_key=idempotency_key,
        )
        self.db.add(attempt)
        self.db.commit()
        self.db.refresh(attempt)

        full_caption = build_full_caption(draft)

        container_id: str | None = None
        media_id: str | None = None
        try:
            container_id = self.publisher.create_container(
                account.ig_user_id,
                access_token,
                draft.image_url or "",
                full_caption,
            )
            attempt.container_id = container_id
            self.db.commit()

            self.publisher.wait_for_container(container_id, access_token)
            media_id = self.publisher.publish_container(
                account.ig_user_id,
                access_token,
                container_id,
            )
        except PublishingTransientError as exc:
            self._mark_attempt_failed(
                scheduled_post,
                attempt,
                exc,
                status="failed",
                retryable=True,
            )
            raise
        except PublishingPermanentError as exc:
            self._mark_attempt_failed(
                scheduled_post,
                attempt,
                exc,
                status="failed",
                retryable=False,
            )
            raise
        except PublishingUncertainError as exc:
            self._mark_attempt_failed(
                scheduled_post,
                attempt,
                exc,
                status="uncertain",
                retryable=False,
            )
            raise
        except PublishingError as exc:
            # Configuration errors (e.g. expired/invalid token, code 190) used
            # to be re-raised without updating state, leaving the post stuck in
            # "publishing" until the lease expired and it became "uncertain".
            self._mark_attempt_failed(
                scheduled_post,
                attempt,
                exc,
                status="failed",
                retryable=False,
            )
            raise
        except Exception as exc:
            logger.error(
                "Unexpected Instagram publishing failure: %s",
                type(exc).__name__,
            )
            self._mark_attempt_failed(
                scheduled_post,
                attempt,
                PublishingUncertainError(),
                status="uncertain",
                retryable=False,
            )
            raise PublishingUncertainError() from exc

        attempt.status = "succeeded"
        attempt.media_id = media_id
        attempt.finished_at = utcnow()
        attempt.response_metadata = {"container_id": container_id}
        scheduled_post.publishing_status = "published"
        scheduled_post.approval_status = "approved"
        scheduled_post.completed_at = utcnow()
        scheduled_post.lease_owner = None
        scheduled_post.lease_expires_at = None
        scheduled_post.last_error = None
        self.db.add(
            PublishingLog(
                scheduled_post_id=scheduled_post.id,
                attempt_id=attempt.id,
                platform_post_id=media_id,
                status="published",
                published_at=utcnow(),
            )
        )
        mark_draft_images_for_cleanup(
            self.db,
            draft.id,
            delay_seconds=settings.temporary_image_published_grace_seconds,
            reason="published",
        )
        self.db.commit()
        return PublishOutcome(
            scheduled_post_id=scheduled_post.id,
            publishing_status="published",
            media_id=media_id,
            container_id=container_id,
        )

    def _mark_attempt_failed(
        self,
        scheduled_post: ScheduledPost,
        attempt: PublishingAttempt,
        error: PublishingError,
        *,
        status: str,
        retryable: bool,
    ) -> None:
        now = utcnow()
        detail = _error_detail(error)
        attempt.status = status
        attempt.error_code = type(error).__name__
        attempt.error_message = detail
        attempt.finished_at = now
        scheduled_post.lease_owner = None
        scheduled_post.lease_expires_at = None
        scheduled_post.last_error = detail
        if status == "uncertain" or not retryable:
            scheduled_post.publishing_status = (
                "uncertain" if status == "uncertain" else "failed"
            )
            scheduled_post.completed_at = now
        elif scheduled_post.attempt_count >= scheduled_post.max_attempts:
            scheduled_post.publishing_status = "failed"
            scheduled_post.completed_at = now
        else:
            scheduled_post.publishing_status = "scheduled"
        self.db.add(
            PublishingLog(
                scheduled_post_id=scheduled_post.id,
                attempt_id=attempt.id,
                status=status,
                error_message=detail,
            )
        )
        if scheduled_post.draft is not None:
            retain_current_image(self.db, scheduled_post.draft)
        self.db.commit()

    @staticmethod
    def _latest_media_id(scheduled_post: ScheduledPost) -> str | None:
        for attempt in reversed(scheduled_post.attempts):
            if attempt.media_id:
                return attempt.media_id
        return None

    def create_scheduled_post(
        self,
        draft_id: UUID,
        scheduled_at: datetime,
        *,
        auto_publish_without_approval: bool = False,
        publishing_mode: str = "scheduled",
    ) -> ScheduledPost:
        draft = self.db.get(ContentDraft, draft_id)
        if draft is None:
            raise PublishingValidationError("Draft not found.")
        if not is_approval_valid(draft):
            raise PublishingApprovalError(
                "Draft must be approved before it can be scheduled."
            )
        validate_caption_length(draft)
        self._require_public_image(draft)
        if scheduled_at.tzinfo is None or scheduled_at.utcoffset() is None:
            raise PublishingValidationError(
                "scheduled_at must be timezone-aware."
            )
        scheduled_at_utc = _as_utc(scheduled_at)
        if scheduled_at_utc is None:
            raise PublishingValidationError("scheduled_at must be timezone-aware.")
        if scheduled_at_utc <= _utcnow():
            raise PublishingValidationError(
                "scheduled_at must be in the future."
            )

        idempotency_key = build_idempotency_key(draft)
        existing = self.db.scalar(
            select(ScheduledPost).where(
                ScheduledPost.idempotency_key == idempotency_key
            )
        )
        if existing is not None:
            raise PublishingStateError(
                "This approved content is already scheduled or published."
            )

        scheduled_post = ScheduledPost(
            draft_id=draft.id,
            publishing_mode=publishing_mode,
            scheduled_at=scheduled_at_utc,
            auto_publish_without_approval=auto_publish_without_approval,
            approval_status="approved",
            publishing_status="scheduled",
            content_hash=ensure_content_hash(draft),
            idempotency_key=idempotency_key,
            max_attempts=settings.scheduler_max_attempts,
        )
        retain_current_image(self.db, draft)
        self.db.add(scheduled_post)
        try:
            self.db.commit()
        except IntegrityError as exc:
            self.db.rollback()
            raise PublishingStateError(
                "This approved content is already scheduled or published."
            ) from exc
        self.db.refresh(scheduled_post)
        return scheduled_post

    def publish_now(
        self,
        draft_id: UUID,
        *,
        worker_id: str | None = None,
    ) -> PublishOutcome:
        draft = self.db.get(ContentDraft, draft_id)
        if draft is None:
            raise PublishingValidationError("Draft not found.")
        if not is_approval_valid(draft):
            raise PublishingApprovalError(
                "Draft must be approved before it can be published."
            )
        self._require_public_image(draft)
        validate_caption_length(draft)
        self._require_connected_account()

        idempotency_key = build_idempotency_key(draft)
        existing = self.db.scalar(
            select(ScheduledPost).where(
                ScheduledPost.idempotency_key == idempotency_key
            )
        )
        if existing is not None:
            if existing.publishing_status == "published":
                return PublishOutcome(
                    scheduled_post_id=existing.id,
                    publishing_status="published",
                    media_id=self._latest_media_id(existing),
                    message="This content has already been published.",
                )
            if existing.publishing_status in {"scheduled", "publishing"}:
                raise PublishingStateError(
                    "This content is already scheduled for publishing."
                )
            return self.publish_scheduled_post(
                existing.id,
                ignore_schedule_time=True,
                worker_id=worker_id,
            )

        scheduled_post = ScheduledPost(
            draft_id=draft.id,
            publishing_mode="instant",
            scheduled_at=_utcnow(),
            auto_publish_without_approval=False,
            approval_status="approved",
            publishing_status="pending",
            content_hash=ensure_content_hash(draft),
            idempotency_key=idempotency_key,
            max_attempts=settings.scheduler_max_attempts,
        )
        retain_current_image(self.db, draft)
        self.db.add(scheduled_post)
        try:
            self.db.commit()
        except IntegrityError as exc:
            self.db.rollback()
            existing = self.db.scalar(
                select(ScheduledPost).where(
                    ScheduledPost.idempotency_key == idempotency_key
                )
            )
            if existing is None:
                raise PublishingStateError(
                    "Could not create the publishing record."
                ) from exc
            scheduled_post = existing
        self.db.refresh(scheduled_post)
        return self.publish_scheduled_post(
            scheduled_post.id,
            ignore_schedule_time=True,
            worker_id=worker_id,
        )

    @staticmethod
    def _require_public_image(draft: ContentDraft) -> None:
        if not is_public_https_url(draft.image_url):
            raise PublishingValidationError(
                "Draft image URL must be a public HTTPS URL before publishing. "
                "Set PUBLIC_BASE_URL to an HTTPS origin Meta can reach and "
                "regenerate the image."
            )

    def _require_connected_account(self) -> None:
        account = self.db.scalar(select(MetaAccount.id).limit(1))
        if account is None:
            raise PublishingConfigurationError(
                "No Instagram account is connected. "
                "Connect one via GET /api/meta/connect-url."
            )

    def retry_scheduled_post(
        self,
        scheduled_post_id: UUID,
        scheduled_at: datetime | None = None,
    ) -> ScheduledPost:
        """Re-queue a failed or uncertain post for the worker.

        Only retry an "uncertain" post after confirming on Instagram that it
        was not actually published, otherwise it may be posted twice.
        """
        scheduled_post = self._get_scheduled_post(
            scheduled_post_id,
            for_update=True,
        )
        if scheduled_post.publishing_status not in {"failed", "uncertain"}:
            raise PublishingStateError(
                "Only failed or uncertain posts can be retried."
            )
        draft = scheduled_post.draft
        if draft is None or not is_approval_valid(draft):
            raise PublishingApprovalError(
                "Draft approval is missing or no longer matches its content."
            )
        current_hash = ensure_content_hash(draft)
        if scheduled_post.content_hash and scheduled_post.content_hash != current_hash:
            raise PublishingApprovalError(
                "Draft content changed after it was scheduled."
            )
        if scheduled_at is not None:
            if scheduled_at.tzinfo is None or scheduled_at.utcoffset() is None:
                raise PublishingValidationError(
                    "scheduled_at must be timezone-aware."
                )
            scheduled_post.scheduled_at = _as_utc(scheduled_at)
        else:
            scheduled_post.scheduled_at = _utcnow()
        scheduled_post.publishing_status = "scheduled"
        # attempt_number is unique per post, so keep counting and extend the
        # budget instead of resetting attempt_count.
        scheduled_post.max_attempts = (
            (scheduled_post.attempt_count or 0) + settings.scheduler_max_attempts
        )
        scheduled_post.last_error = None
        scheduled_post.completed_at = None
        scheduled_post.lease_owner = None
        scheduled_post.lease_expires_at = None
        retain_current_image(self.db, draft)
        self.db.commit()
        self.db.refresh(scheduled_post)
        return scheduled_post

    def cancel_scheduled_post(
        self,
        scheduled_post_id: UUID,
        reason: str | None = None,
    ) -> ScheduledPost:
        scheduled_post = self._get_scheduled_post(
            scheduled_post_id,
            for_update=True,
        )
        if scheduled_post.publishing_status in {
            "published",
            "publishing",
            "uncertain",
        }:
            raise PublishingStateError(
                "A published, in-progress, or uncertain post cannot be cancelled."
            )
        if scheduled_post.publishing_status == "cancelled":
            return scheduled_post
        scheduled_post.publishing_status = "cancelled"
        scheduled_post.cancel_reason = reason or "Cancelled by admin."
        scheduled_post.completed_at = utcnow()
        scheduled_post.lease_owner = None
        scheduled_post.lease_expires_at = None
        scheduled_post.idempotency_key = None
        self.db.commit()
        self.db.refresh(scheduled_post)
        return scheduled_post

    def list_scheduled_posts(self) -> list[ScheduledPost]:
        return list(
            self.db.scalars(
                select(ScheduledPost).order_by(
                    ScheduledPost.created_at.desc()
                )
            ).all()
        )

    def get_scheduled_post(self, scheduled_post_id: UUID) -> ScheduledPost:
        scheduled_post = self.db.get(ScheduledPost, scheduled_post_id)
        if scheduled_post is None:
            raise PublishingNotFoundError()
        return scheduled_post

    def list_attempts(
        self,
        scheduled_post_id: UUID,
    ) -> list[PublishingAttempt]:
        self.get_scheduled_post(scheduled_post_id)
        return list(
            self.db.scalars(
                select(PublishingAttempt)
                .where(
                    PublishingAttempt.scheduled_post_id == scheduled_post_id
                )
                .order_by(PublishingAttempt.attempt_number)
            ).all()
        )

    def close(self) -> None:
        for client in (self.publisher, self.meta_auth):
            close = getattr(client, "close", None)
            if callable(close):
                try:
                    close()
                except Exception:
                    logger.debug("Failed to close a publishing client.")
