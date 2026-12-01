from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from typing import Any

from app.database.models import (
    ApprovalEvent,
    ContentDraft,
    DraftRevision,
    utcnow,
)


class DraftDomainError(RuntimeError):
    http_status = 400
    public_message = "Draft operation failed."

    def __init__(self, message: str | None = None) -> None:
        if message:
            self.public_message = message
        super().__init__(message or self.public_message)


class DraftValidationError(DraftDomainError):
    http_status = 422
    public_message = "Draft content is invalid."


class DraftConflictError(DraftDomainError):
    http_status = 409
    public_message = "Draft content has changed."


class DraftStateError(DraftDomainError):
    http_status = 409
    public_message = "Draft is not in a valid state for this operation."


def compute_content_hash(
    *,
    caption: str | None,
    hashtags: list[str] | None,
    image_url: str | None,
    image_path: str | None,
    content_format: str | None,
) -> str:
    canonical = {
        "caption": (caption or "").strip(),
        "hashtags": [str(tag).strip() for tag in (hashtags or [])],
        "image_url": (image_url or "").strip(),
        "image_path": (image_path or "").strip(),
        "content_format": (content_format or "").strip(),
    }
    payload = json.dumps(
        canonical,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def refresh_content_hash(draft: ContentDraft) -> str:
    draft.content_hash = compute_content_hash(
        caption=draft.caption,
        hashtags=draft.hashtags,
        image_url=draft.image_url,
        image_path=draft.image_path,
        content_format=draft.content_format,
    )
    return draft.content_hash


def ensure_content_hash(draft: ContentDraft) -> str:
    current_hash = compute_content_hash(
        caption=draft.caption,
        hashtags=draft.hashtags,
        image_url=draft.image_url,
        image_path=draft.image_path,
        content_format=draft.content_format,
    )
    if draft.content_hash != current_hash:
        draft.content_hash = current_hash
    return current_hash


def is_approval_valid(draft: ContentDraft) -> bool:
    if draft.status != "approved" or not draft.approved_content_hash:
        return False
    current_hash = ensure_content_hash(draft)
    return draft.approved_content_hash == current_hash


def _add_revision(draft: ContentDraft, source: str, change_note: str | None) -> None:
    draft.revision_count = (draft.revision_count or 0) + 1
    draft.revisions.append(
        DraftRevision(
            revision_number=draft.revision_count,
            caption=draft.caption,
            hashtags=list(draft.hashtags or []),
            image_url=draft.image_url,
            image_path=draft.image_path,
            image_prompt=draft.image_prompt,
            image_alt_text=draft.image_alt_text,
            content_format=draft.content_format,
            content_hash=draft.content_hash or "",
            source=source,
            change_note=change_note,
        )
    )


def invalidate_approval(draft: ContentDraft, *, reason: str) -> None:
    if draft.status == "approved" or draft.approved_content_hash:
        draft.status = "pending_approval"
        draft.approved_content_hash = None
        draft.approved_at = None
        draft.approval_metadata = {}
        draft.approval_events.append(
            ApprovalEvent(
                action="approval_revoked",
                reason=reason,
                content_hash=draft.content_hash,
            )
        )


def apply_generated_content(
    draft: ContentDraft,
    *,
    caption: str | None,
    hashtags: list[str] | None,
    image_prompt: str | None,
    image_alt_text: str | None,
    image_url: str | None,
    image_path: str | None,
    content_format: str | None,
    topic: str | None = None,
    source: str = "generated",
    change_note: str | None = None,
) -> ContentDraft:
    previous_hash = draft.content_hash
    draft.caption = caption
    draft.hashtags = list(hashtags or [])
    draft.image_prompt = image_prompt
    draft.image_alt_text = image_alt_text
    draft.image_url = image_url
    draft.image_path = image_path
    draft.content_format = content_format
    if topic:
        draft.topic = topic
    refresh_content_hash(draft)

    if (
        previous_hash != draft.content_hash
        and (draft.status == "approved" or draft.approved_content_hash)
    ):
        invalidate_approval(
            draft,
            reason="Content changed after approval; approval was invalidated.",
        )
    elif draft.status in {"draft", "rejected"}:
        draft.status = "pending_approval"
        draft.rejection_reason = None

    draft.rejection_reason = None if draft.status != "rejected" else (
        draft.rejection_reason
    )
    _add_revision(draft, source, change_note)
    draft.updated_at = utcnow()
    return draft


def update_draft_content(
    draft: ContentDraft,
    *,
    caption: str | None,
    hashtags: list[str] | None,
    image_prompt: str | None,
    image_alt_text: str | None,
    image_url: str | None,
    content_format: str | None,
    change_note: str | None,
    fields_set: set[str],
) -> ContentDraft:
    if not fields_set:
        raise DraftValidationError("At least one field must be supplied.")

    previous_hash = ensure_content_hash(draft)
    if "caption" in fields_set:
        draft.caption = caption
    if "hashtags" in fields_set:
        draft.hashtags = list(hashtags or [])
    if "image_prompt" in fields_set:
        draft.image_prompt = image_prompt
    if "image_alt_text" in fields_set:
        draft.image_alt_text = image_alt_text
    if "image_url" in fields_set:
        draft.image_url = image_url
    if "content_format" in fields_set:
        draft.content_format = content_format

    refresh_content_hash(draft)
    if previous_hash != draft.content_hash:
        invalidate_approval(
            draft,
            reason="Content edited after approval; approval was invalidated.",
        )
        draft.status = "pending_approval"
        _add_revision(draft, "manual", change_note)
    draft.updated_at = utcnow()
    return draft


def approve_draft(
    draft: ContentDraft,
    *,
    expected_content_hash: str | None = None,
    actor: str | None = None,
    reason: str | None = None,
) -> ContentDraft:
    if not (draft.caption or "").strip():
        raise DraftValidationError("Draft must have a caption before approval.")
    if not draft.hashtags:
        raise DraftValidationError("Draft must have hashtags before approval.")
    if not (draft.image_url or draft.image_path):
        raise DraftValidationError("Draft must have an image before approval.")

    current_hash = ensure_content_hash(draft)
    if expected_content_hash and expected_content_hash != current_hash:
        raise DraftConflictError(
            "Draft content no longer matches the expected content hash."
        )
    if draft.status == "approved" and draft.approved_content_hash == current_hash:
        return draft

    draft.status = "approved"
    draft.approved_content_hash = current_hash
    draft.approved_at = datetime.now(timezone.utc)
    draft.rejection_reason = None
    draft.approval_metadata = {
        "actor": actor,
        "reason": reason,
        "approved_content_hash": current_hash,
    }
    draft.approval_events.append(
        ApprovalEvent(
            action="approved",
            actor=actor,
            reason=reason,
            content_hash=current_hash,
            event_metadata={"approved_content_hash": current_hash},
        )
    )
    draft.updated_at = utcnow()
    return draft


def reject_draft(
    draft: ContentDraft,
    *,
    reason: str,
    actor: str | None = None,
) -> ContentDraft:
    reason = reason.strip()
    if not reason:
        raise DraftValidationError("A rejection reason is required.")

    draft.status = "rejected"
    draft.approved_content_hash = None
    draft.approved_at = None
    draft.approval_metadata = {}
    draft.rejection_reason = reason
    draft.approval_events.append(
        ApprovalEvent(
            action="rejected",
            actor=actor,
            reason=reason,
            content_hash=draft.content_hash,
        )
    )
    draft.updated_at = utcnow()
    return draft


def draft_snapshot(draft: ContentDraft) -> dict[str, Any]:
    return {
        "caption": draft.caption,
        "hashtags": list(draft.hashtags or []),
        "image_prompt": draft.image_prompt,
        "image_alt_text": draft.image_alt_text,
        "content_format": draft.content_format,
    }
