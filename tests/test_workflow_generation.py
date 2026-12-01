from __future__ import annotations

import asyncio
from typing import Any
from uuid import uuid4

from langgraph.checkpoint.memory import InMemorySaver
from sqlalchemy import select
from sqlalchemy.orm import sessionmaker

from app.agents.content_workflow import ContentWorkflowRuntime
from app.api.routes.workflows import get_workflow_runtime
from app.main import app
from app.database.models import ContentDraft
from app.schemas.content_plan import ContentPlan
from app.schemas.generation import ContentPackage
from app.schemas.research import ResearchResult
from app.services.gemini import GeminiAPIError
from app.services.gemini_image import GeneratedImage, ImageAPIError
from app.services.storage import StoredImage


def valid_result() -> ResearchResult:
    return ResearchResult(
        title="AI in universities",
        url="https://example.com/ai-universities",
        content="Universities are adopting AI tools for teaching and research.",
        score=0.93,
        published_date="2026-10-01",
    )


def valid_plan() -> ContentPlan:
    return ContentPlan(
        topic="AI in university education",
        target_audience="University students",
        content_angle="Practical applications of AI in education",
        content_type="single_image",
        visual_concept="Modern university learning environment",
        key_points=[
            "Personalized learning",
            "Research assistance",
            "Administrative automation",
        ],
        suggested_caption_direction="Educational and engaging",
        suggested_tone="Informative",
    )


def valid_package() -> ContentPackage:
    return ContentPackage(
        caption="AI is changing how students learn and research.",
        hashtags=["#AI", "#Education"],
        image_prompt="A bright modern university library with students using laptops.",
        image_alt_text="Students studying with laptops in a modern university library.",
        content_format="single_image",
    )


class StubResearchService:
    def __init__(self, results: list[ResearchResult] | None = None) -> None:
        self.results = results or []

    def search(self, query: str, max_results: int | None = None):
        return self.results

    def close(self) -> None:
        pass


class StubPlanningService:
    def __init__(self, plan: ContentPlan | None = None) -> None:
        self.plan = plan

    def generate_content_plan(self, prompt: str) -> ContentPlan:
        assert self.plan is not None
        return self.plan

    def close(self) -> None:
        pass


class StubGenerationService:
    def __init__(
        self,
        package: ContentPackage | None = None,
        error: Exception | None = None,
        fail_times: int = 0,
    ) -> None:
        self.package = package
        self.error = error
        self.fail_times = fail_times
        self.calls = 0

    def generate_content_package(
        self,
        user_prompt: str,
        content_plan: dict[str, Any],
        research_results: list[dict[str, Any]] | None = None,
        instructions: str | None = None,
    ) -> ContentPackage:
        self.calls += 1
        if self.error is not None and (
            self.fail_times == 0 or self.calls <= self.fail_times
        ):
            raise self.error
        assert self.package is not None
        return self.package

    def close(self) -> None:
        pass


class StubImageService:
    def __init__(
        self,
        error: Exception | None = None,
        fail_times: int = 0,
    ) -> None:
        self.error = error
        self.fail_times = fail_times
        self.prompts: list[str] = []

    def generate_image(self, prompt: str) -> GeneratedImage:
        self.prompts.append(prompt)
        if self.error is not None and (
            self.fail_times == 0 or len(self.prompts) <= self.fail_times
        ):
            raise self.error
        return GeneratedImage(
            image_bytes=b"fake-png-bytes",
            mime_type="image/png",
            model="test-image-model",
            prompt=prompt,
        )

    def close(self) -> None:
        pass


class StubStorage:
    def __init__(self) -> None:
        self.saved: list[tuple[str, bytes, str]] = []

    def save_image(
        self,
        draft_id: str,
        image_bytes: bytes,
        mime_type: str,
    ) -> StoredImage:
        self.saved.append((draft_id, image_bytes, mime_type))
        return StoredImage(
            path=f"media/{draft_id}/image.png",
            public_url=f"https://cdn.example.com/{draft_id}/image.png",
            mime_type=mime_type,
            size_bytes=len(image_bytes),
        )


def make_runtime(
    db_engine,
    generation: StubGenerationService,
    image: StubImageService,
    storage: StubStorage,
) -> ContentWorkflowRuntime:
    factory = sessionmaker(
        bind=db_engine,
        autoflush=False,
        expire_on_commit=False,
    )
    return ContentWorkflowRuntime(
        InMemorySaver(),
        research_service_factory=lambda: StubResearchService([valid_result()]),
        planning_service_factory=lambda: StubPlanningService(valid_plan()),
        generation_service_factory=lambda: generation,
        image_service_factory=lambda: image,
        storage_service_factory=lambda: storage,
        session_factory=factory,
    )


def test_full_workflow_creates_pending_approval_draft(db_engine) -> None:
    generation = StubGenerationService(valid_package())
    image = StubImageService()
    storage = StubStorage()
    runtime = make_runtime(db_engine, generation, image, storage)

    result = asyncio.run(
        runtime.start_generation_workflow("Create a post about AI in education.")
    )

    assert result["workflow_status"] == "completed"
    assert result["current_step"] == "completed"
    assert result["generated_content"]["caption"] == valid_package().caption
    assert result["image_url"] == (
        f"https://cdn.example.com/{result['thread_id']}/image.png"
    )
    assert result["draft_id"]
    assert image.prompts == [valid_package().image_prompt]
    assert len(storage.saved) == 1

    factory = sessionmaker(bind=db_engine, expire_on_commit=False)
    with factory() as session:
        draft = session.scalar(
            select(ContentDraft).where(
                ContentDraft.thread_id == result["thread_id"]
            )
        )
        assert draft is not None
        assert draft.status == "pending_approval"
        assert draft.caption == valid_package().caption
        assert draft.hashtags == valid_package().hashtags
        assert draft.image_url is not None
        assert draft.content_hash == result["content_hash"]
        assert draft.revision_count == 1
        assert len(draft.revisions) == 1


def test_resume_after_image_failure_completes_draft(db_engine) -> None:
    generation = StubGenerationService(valid_package())
    image = StubImageService(error=ImageAPIError(), fail_times=1)
    storage = StubStorage()
    runtime = make_runtime(db_engine, generation, image, storage)

    started = asyncio.run(runtime.start_generation_workflow("AI in education"))
    assert started["workflow_status"] == "image_failed"
    assert started["error_code"] == "gemini_image_api"

    resumed, was_resumed, message = asyncio.run(
        runtime.resume_workflow(started["thread_id"])
    )

    assert was_resumed is True
    assert resumed["workflow_status"] == "completed"
    assert resumed["draft_id"]
    assert len(image.prompts) == 2
    assert message == (
        "Workflow resumed from the preserved generated content."
    )

    factory = sessionmaker(bind=db_engine, expire_on_commit=False)
    with factory() as session:
        drafts = session.scalars(select(ContentDraft)).all()
        assert len(drafts) == 1


def test_resume_after_generation_failure_completes_draft(db_engine) -> None:
    generation = StubGenerationService(
        valid_package(),
        error=GeminiAPIError(),
        fail_times=1,
    )
    image = StubImageService()
    storage = StubStorage()
    runtime = make_runtime(db_engine, generation, image, storage)

    started = asyncio.run(runtime.start_generation_workflow("AI in education"))
    assert started["workflow_status"] == "generation_failed"
    assert started["error_code"] == "gemini_error"

    resumed, was_resumed, message = asyncio.run(
        runtime.resume_workflow(started["thread_id"])
    )

    assert was_resumed is True
    assert resumed["workflow_status"] == "completed"
    assert generation.calls == 2
    assert message == "Workflow resumed from the preserved content plan."


def test_full_workflow_is_unavailable_without_factories() -> None:
    runtime = ContentWorkflowRuntime(InMemorySaver())

    try:
        asyncio.run(runtime.start_generation_workflow("AI in education"))
    except Exception as exc:
        assert exc.__class__.__name__ == "WorkflowUnavailableError"
    else:
        raise AssertionError("Expected WorkflowUnavailableError")


def test_full_workflow_api_returns_pending_approval_draft(
    db_engine,
    client,
) -> None:
    runtime = make_runtime(
        db_engine,
        StubGenerationService(valid_package()),
        StubImageService(),
        StubStorage(),
    )
    app.dependency_overrides[get_workflow_runtime] = lambda: runtime

    response = client.post(
        "/api/workflows/content",
        json={"prompt": "Create a post about AI in education."},
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["workflow_status"] == "completed"
    assert payload["draft_id"]
    assert payload["generated_content"]["caption"] == valid_package().caption
