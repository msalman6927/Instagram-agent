from __future__ import annotations

import uuid
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.security import require_admin_token, require_auth
from app.database.models import ApprovalEvent, ContentDraft, DraftRevision
from app.database.session import get_db
from app.schemas.content_plan import ContentPlan
from app.schemas.draft import (
    ApprovalEventRead,
    DraftApproveRequest,
    DraftCreate,
    DraftRead,
    DraftRejectRequest,
    DraftRevisionRead,
    DraftUpdate,
)
from app.schemas.generation import ContentPackage, DraftRegenerateRequest
from app.services.draft_service import (
    DraftValidationError,
    apply_generated_content,
    approve_draft,
    reject_draft,
    update_draft_content,
)
from app.services.gemini import get_gemini_service
from app.services.gemini_image import get_gemini_image_service
from app.services.storage import get_storage_service
from app.services.temporary_images import (
    associate_images_with_draft,
    mark_draft_images_for_cleanup,
    retain_current_image,
)
from app.core.config import settings

router = APIRouter(
    prefix="/api/drafts",
    tags=["drafts"],
    dependencies=[Depends(require_auth)],
)


def _get_draft_or_404(db: Session, draft_id: uuid.UUID) -> ContentDraft:
    draft = db.get(ContentDraft, draft_id)
    if draft is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Draft not found.",
        )
    return draft


@router.post("", response_model=DraftRead, status_code=status.HTTP_201_CREATED)
def create_draft(
    payload: DraftCreate,
    db: Session = Depends(get_db),
) -> ContentDraft:
    draft = ContentDraft(
        prompt=payload.prompt,
        research_sources=[],
        approval_metadata={},
        status="draft",
    )
    db.add(draft)
    db.commit()
    db.refresh(draft)
    return draft


@router.get("", response_model=list[DraftRead])
def list_drafts(db: Session = Depends(get_db)) -> list[ContentDraft]:
    statement = select(ContentDraft).order_by(ContentDraft.created_at.desc())
    return list(db.scalars(statement).all())


@router.get("/{draft_id}", response_model=DraftRead)
def get_draft(
    draft_id: uuid.UUID,
    db: Session = Depends(get_db),
) -> ContentDraft:
    return _get_draft_or_404(db, draft_id)


@router.patch(
    "/{draft_id}",
    response_model=DraftRead,
    dependencies=[Depends(require_admin_token)],
    summary="Edit a draft and invalidate any existing approval",
)
def edit_draft(
    draft_id: uuid.UUID,
    payload: DraftUpdate,
    db: Session = Depends(get_db),
) -> ContentDraft:
    draft = _get_draft_or_404(db, draft_id)
    fields_set = set(payload.model_fields_set) - {"change_note"}
    update_draft_content(
        draft,
        caption=payload.caption,
        hashtags=payload.hashtags,
        image_prompt=payload.image_prompt,
        image_alt_text=payload.image_alt_text,
        image_url=payload.image_url,
        content_format=payload.content_format,
        change_note=payload.change_note,
        fields_set=fields_set,
    )
    db.commit()
    db.refresh(draft)
    return draft


@router.post(
    "/{draft_id}/approve",
    response_model=DraftRead,
    dependencies=[Depends(require_admin_token)],
    summary="Approve the exact current draft content",
)
def approve_draft_endpoint(
    draft_id: uuid.UUID,
    payload: DraftApproveRequest,
    db: Session = Depends(get_db),
) -> ContentDraft:
    draft = _get_draft_or_404(db, draft_id)
    approve_draft(
        draft,
        expected_content_hash=payload.expected_content_hash,
        actor=payload.actor or "admin",
        reason=payload.reason,
    )
    retain_current_image(db, draft)
    db.commit()
    db.refresh(draft)
    return draft


@router.post(
    "/{draft_id}/reject",
    response_model=DraftRead,
    dependencies=[Depends(require_admin_token)],
    summary="Reject a draft with a required reason",
)
def reject_draft_endpoint(
    draft_id: uuid.UUID,
    payload: DraftRejectRequest,
    db: Session = Depends(get_db),
) -> ContentDraft:
    draft = _get_draft_or_404(db, draft_id)
    reject_draft(
        draft,
        reason=payload.reason,
        actor=payload.actor or "admin",
    )
    mark_draft_images_for_cleanup(
        db,
        draft.id,
        delay_seconds=settings.temporary_image_rejected_grace_seconds,
        reason="rejected",
    )
    db.commit()
    db.refresh(draft)
    return draft


@router.get(
    "/{draft_id}/revisions",
    response_model=list[DraftRevisionRead],
    dependencies=[Depends(require_admin_token)],
)
def list_draft_revisions(
    draft_id: uuid.UUID,
    db: Session = Depends(get_db),
) -> list[DraftRevision]:
    _get_draft_or_404(db, draft_id)
    return list(
        db.scalars(
            select(DraftRevision)
            .where(DraftRevision.draft_id == draft_id)
            .order_by(DraftRevision.revision_number)
        ).all()
    )


@router.get(
    "/{draft_id}/approval-events",
    response_model=list[ApprovalEventRead],
    dependencies=[Depends(require_admin_token)],
)
def list_approval_events(
    draft_id: uuid.UUID,
    db: Session = Depends(get_db),
) -> list[ApprovalEvent]:
    _get_draft_or_404(db, draft_id)
    return list(
        db.scalars(
            select(ApprovalEvent)
            .where(ApprovalEvent.draft_id == draft_id)
            .order_by(ApprovalEvent.created_at)
        ).all()
    )


@router.post(
    "/{draft_id}/regenerate",
    response_model=DraftRead,
    dependencies=[Depends(require_admin_token)],
    summary="Regenerate draft content and/or image with Gemini",
)
def regenerate_draft(
    draft_id: uuid.UUID,
    payload: DraftRegenerateRequest,
    db: Session = Depends(get_db),
) -> ContentDraft:
    draft = _get_draft_or_404(db, draft_id)
    if not payload.regenerate_content and not payload.regenerate_image:
        raise DraftValidationError(
            "At least one of regenerate_content or regenerate_image must be true."
        )
    if not draft.content_plan:
        raise DraftValidationError(
            "Draft has no content plan and cannot be regenerated."
        )
    try:
        plan = ContentPlan.model_validate(draft.content_plan)
    except Exception as exc:
        raise DraftValidationError("Draft content plan is invalid.") from exc

    image_url = draft.image_url
    image_path = draft.image_path
    generated_image_path: str | None = None
    pack: ContentPackage

    if payload.regenerate_content:
        service = get_gemini_service()
        try:
            pack = service.generate_content_package(
                draft.prompt,
                plan.model_dump(mode="json"),
                draft.research_sources,
                instructions=payload.change_note,
            )
        finally:
            service.close()
    else:
        try:
            pack = ContentPackage.model_validate(
                {
                    "caption": draft.caption,
                    "hashtags": draft.hashtags or [],
                    "image_prompt": draft.image_prompt,
                    "image_alt_text": draft.image_alt_text,
                    "content_format": draft.content_format,
                }
            )
        except Exception as exc:
            raise DraftValidationError(
                "Draft does not contain a complete content package."
            ) from exc

    if payload.regenerate_image:
        image_service = get_gemini_image_service()
        try:
            generated_image = image_service.generate_image(pack.image_prompt)
        finally:
            image_service.close()
        stored = get_storage_service().save_image(
            str(draft.id),
            generated_image.image_bytes,
            generated_image.mime_type,
        )
        image_url = stored.public_url
        image_path = stored.path
        generated_image_path = stored.path

    apply_generated_content(
        draft,
        caption=pack.caption,
        hashtags=pack.hashtags,
        image_prompt=pack.image_prompt,
        image_alt_text=pack.image_alt_text,
        image_url=image_url,
        image_path=image_path,
        content_format=pack.content_format,
        topic=plan.topic,
        source="revised",
        change_note=payload.change_note,
    )
    if generated_image_path is not None:
        associate_images_with_draft(
            db,
            draft.id,
            reference_id=str(draft.id),
            current_path=generated_image_path,
        )
    db.commit()
    db.refresh(draft)
    return draft
