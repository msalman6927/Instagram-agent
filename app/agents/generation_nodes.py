from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable
from typing import Any

from pydantic import ValidationError
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.agents.nodes import _close_service
from app.agents.state import ContentWorkflowState
from app.database.models import ContentDraft
from app.schemas.content_plan import ContentPlan
from app.schemas.generation import ContentPackage
from app.services.draft_service import apply_generated_content, compute_content_hash
from app.services.temporary_images import associate_images_with_draft
from app.services.gemini import (
    GeminiNotConfiguredError,
    GeminiRateLimitError,
    GeminiResponseError,
    GeminiService,
    GeminiServiceError,
    GeminiTimeoutError,
)
from app.services.gemini_image import (
    GeminiImageService,
    ImageAPIError,
    ImageAuthenticationError,
    ImageBudgetError,
    ImageGenerationError,
    ImageNotConfiguredError,
    ImageRateLimitError,
    ImageResponseError,
    ImageTimeoutError,
)
from app.services.storage import StorageError

logger = logging.getLogger(__name__)

GenerationServiceFactory = Callable[[], GeminiService]
ImageServiceFactory = Callable[[], GeminiImageService]
StorageFactory = Callable[[], Any]
SessionFactory = Callable[[], Session]


def _generation_error_code(exc: GeminiServiceError) -> str:
    if isinstance(exc, GeminiNotConfiguredError):
        return "gemini_not_configured"
    if isinstance(exc, GeminiRateLimitError):
        return "gemini_rate_limit"
    if isinstance(exc, GeminiTimeoutError):
        return "gemini_timeout"
    if isinstance(exc, GeminiResponseError):
        return "gemini_response"
    return "gemini_error"


def _image_error_code(exc: ImageGenerationError) -> str:
    if isinstance(exc, ImageNotConfiguredError):
        return "gemini_image_not_configured"
    if isinstance(exc, ImageRateLimitError):
        return "gemini_image_rate_limit"
    if isinstance(exc, ImageTimeoutError):
        return "gemini_image_timeout"
    if isinstance(exc, ImageResponseError):
        return "gemini_image_response"
    if isinstance(exc, (ImageAuthenticationError, ImageBudgetError, ImageAPIError)):
        return "gemini_image_api"
    return "gemini_image_error"


def _generation_failure(message: str, error_code: str) -> ContentWorkflowState:
    return ContentWorkflowState(
        current_step="generation_failed",
        workflow_status="generation_failed",
        error_message=message,
        error_code=error_code,
    )


def _image_failure(message: str, error_code: str) -> ContentWorkflowState:
    return ContentWorkflowState(
        current_step="image_failed",
        workflow_status="image_failed",
        error_message=message,
        error_code=error_code,
    )


def make_content_generation_node(
    service_factory: GenerationServiceFactory,
) -> Callable[[ContentWorkflowState], Any]:
    async def content_generation_node(
        state: ContentWorkflowState,
    ) -> ContentWorkflowState:
        user_prompt = (state.get("user_prompt") or "").strip()
        plan_payload = state.get("content_plan")
        research_results = state.get("research_results") or []
        if not user_prompt or not plan_payload:
            return _generation_failure(
                "Workflow state is incomplete.",
                "invalid_workflow_state",
            )

        try:
            plan = ContentPlan.model_validate(plan_payload)
        except ValidationError:
            return _generation_failure(
                "Workflow content plan is invalid.",
                "invalid_workflow_state",
            )

        service: Any | None = None
        try:
            service = service_factory()
            package = await asyncio.to_thread(
                service.generate_content_package,
                user_prompt,
                plan.model_dump(mode="json"),
                research_results,
            )
            validated = (
                package
                if isinstance(package, ContentPackage)
                else ContentPackage.model_validate(package)
            )
        except GeminiServiceError as exc:
            logger.error(
                "Workflow content generation failed: %s",
                type(exc).__name__,
            )
            return _generation_failure(
                exc.public_message,
                _generation_error_code(exc),
            )
        except ValidationError:
            return _generation_failure(
                "Gemini returned invalid generated content.",
                "gemini_response",
            )
        except ValueError:
            return _generation_failure(
                "The workflow prompt could not be used for content generation.",
                "invalid_generation_prompt",
            )
        except Exception as exc:
            logger.error(
                "Unexpected workflow content generation failure: %s",
                type(exc).__name__,
            )
            return _generation_failure(
                "Content generation failed unexpectedly.",
                "generation_error",
            )
        finally:
            _close_service(service)

        return ContentWorkflowState(
            generated_content=validated.model_dump(mode="json"),
            current_step="generation_complete",
            workflow_status="generation_completed",
            error_message=None,
            error_code=None,
        )

    return content_generation_node


def make_image_generation_node(
    image_service_factory: ImageServiceFactory,
    storage_factory: StorageFactory,
) -> Callable[[ContentWorkflowState], Any]:
    async def image_generation_node(
        state: ContentWorkflowState,
    ) -> ContentWorkflowState:
        content_payload = state.get("generated_content")
        thread_id = state.get("thread_id")
        if not content_payload or not thread_id:
            return _image_failure(
                "Workflow state is incomplete.",
                "invalid_workflow_state",
            )

        try:
            content = ContentPackage.model_validate(content_payload)
        except ValidationError:
            return _image_failure(
                "Workflow generated content is invalid.",
                "invalid_workflow_state",
            )

        image_service: Any | None = None
        try:
            image_service = image_service_factory()
            generated_image = await asyncio.to_thread(
                image_service.generate_image,
                content.image_prompt,
            )
            storage = storage_factory()
            stored = await asyncio.to_thread(
                storage.save_image,
                thread_id,
                generated_image.image_bytes,
                generated_image.mime_type,
            )
        except ImageGenerationError as exc:
            logger.error(
                "Workflow image generation failed: %s",
                type(exc).__name__,
            )
            return _image_failure(
                exc.public_message,
                _image_error_code(exc),
            )
        except StorageError as exc:
            logger.error(
                "Workflow image storage failed: %s",
                type(exc).__name__,
            )
            return _image_failure(
                exc.public_message,
                "storage_error",
            )
        except ValueError:
            return _image_failure(
                "The image prompt could not be used.",
                "invalid_image_prompt",
            )
        except Exception as exc:
            logger.error(
                "Unexpected workflow image generation failure: %s",
                type(exc).__name__,
            )
            return _image_failure(
                "Image generation failed unexpectedly.",
                "image_error",
            )
        finally:
            _close_service(image_service)

        return ContentWorkflowState(
            image_path=stored.path,
            image_url=stored.public_url,
            image_mime_type=stored.mime_type,
            current_step="image_complete",
            workflow_status="image_completed",
            error_message=None,
            error_code=None,
        )

    return image_generation_node


def _persist_draft(
    session_factory: SessionFactory,
    state: ContentWorkflowState,
) -> ContentWorkflowState:
    thread_id = state.get("thread_id")
    content_payload = state.get("generated_content")
    plan_payload = state.get("content_plan")
    image_path = state.get("image_path")
    image_url = state.get("image_url")
    if not thread_id or not content_payload or not plan_payload:
        raise ValueError("Workflow state is incomplete.")

    content = ContentPackage.model_validate(content_payload)
    plan = ContentPlan.model_validate(plan_payload)
    topics = plan.topic
    new_hash = compute_content_hash(
        caption=content.caption,
        hashtags=content.hashtags,
        image_url=image_url,
        image_path=image_path,
        content_format=content.content_format,
    )

    with session_factory() as db:
        draft = db.scalar(
            select(ContentDraft).where(ContentDraft.thread_id == thread_id)
        )
        created = draft is None
        if draft is None:
            draft = ContentDraft(
                prompt=state.get("user_prompt") or "",
                research_summary=None,
                research_sources=state.get("research_results") or [],
                content_plan=plan.model_dump(mode="json"),
                thread_id=thread_id,
                status="pending_approval",
            )
            db.add(draft)
            db.flush()

        if created or draft.content_hash != new_hash:
            apply_generated_content(
                draft,
                caption=content.caption,
                hashtags=content.hashtags,
                image_prompt=content.image_prompt,
                image_alt_text=content.image_alt_text,
                image_url=image_url,
                image_path=image_path,
                content_format=content.content_format,
                topic=topics,
                source="generated",
                change_note="Generated by the content workflow.",
            )
        draft.content_plan = plan.model_dump(mode="json")
        associate_images_with_draft(
            db,
            draft.id,
            reference_id=thread_id,
            current_path=image_path,
        )
        db.commit()
        db.refresh(draft)
        draft_id = str(draft.id)
        content_hash = draft.content_hash or new_hash

    return ContentWorkflowState(
        draft_id=draft_id,
        content_hash=content_hash,
        current_step="completed",
        workflow_status="completed",
        error_message=None,
        error_code=None,
    )


def make_draft_persistence_node(
    session_factory: SessionFactory,
) -> Callable[[ContentWorkflowState], Any]:
    async def draft_persistence_node(
        state: ContentWorkflowState,
    ) -> ContentWorkflowState:
        try:
            return await asyncio.to_thread(
                _persist_draft,
                session_factory,
                state,
            )
        except (ValueError, ValidationError):
            logger.error("Workflow draft state is invalid.")
            return ContentWorkflowState(
                current_step="draft_save_failed",
                workflow_status="draft_save_failed",
                error_message="Workflow draft state is invalid.",
                error_code="invalid_workflow_state",
            )
        except Exception as exc:
            logger.exception(
                "Workflow draft persistence failed: %s",
                type(exc).__name__,
            )
            return ContentWorkflowState(
                current_step="draft_save_failed",
                workflow_status="draft_save_failed",
                error_message="Generated draft could not be saved.",
                error_code="draft_save_error",
            )

    return draft_persistence_node
