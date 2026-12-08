from __future__ import annotations

import asyncio
from typing import Any
from uuid import uuid4

from langgraph.checkpoint.memory import InMemorySaver
from sqlalchemy import select
from sqlalchemy.orm import sessionmaker

from app.agents.content_workflow import ContentWorkflowRuntime
from app.agents.generation_nodes import _persist_draft
from app.agents.state import create_initial_state
from app.api.routes.workflows import get_workflow_runtime
from app.main import app
from app.database.models import ContentDraft, TemporaryImage
from app.schemas.content_plan import ContentPlan
from app.schemas.generation import ContentPackage
from app.schemas.research import ResearchResult
from app.services.gemini import GeminiAPIError
from app.services.gemini_image import GeneratedImage, ImageAPIError
from app.services.storage import PostgresStorageBackend, StoredImage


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
    bypass_auth,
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


def test_full_workflow_links_postgres_image_to_draft(db_engine) -> None:
    factory = sessionmaker(
        bind=db_engine,
        autoflush=False,
        expire_on_commit=False,
    )
    storage = PostgresStorageBackend(
        factory,
        public_base_url="https://media.example.com",
    )
    runtime = make_runtime(
        db_engine,
        StubGenerationService(valid_package()),
        StubImageService(),
        storage,
    )

    result = asyncio.run(
        runtime.start_generation_workflow("Create a post about AI in education.")
    )

    assert result["workflow_status"] == "completed"
    assert result["image_url"].startswith(
        "https://media.example.com/api/images/"
    )
    with factory() as session:
        draft = session.scalar(select(ContentDraft))
        image = session.scalar(select(TemporaryImage))
        assert draft is not None
        assert image is not None
        assert image.draft_id == draft.id
        assert image.reference_id == result["thread_id"]
        assert image.path == draft.image_path
        assert image.status == "active"


def test_persist_draft_with_local_image_path_and_no_url(db_engine) -> None:
    factory = sessionmaker(bind=db_engine, autoflush=False, expire_on_commit=False)
    plan = ContentPlan(
        topic="5 AI tools university students should know in 2026",
        target_audience="University and college students",
        content_angle="Educational breakdown of essential AI tools",
        content_type="carousel",
        visual_concept="Clean slide designs with bold tool names and icons",
        key_points=[
            "ChatGPT is useful for learning and writing",
            "Google Gemini helps explore complex ideas",
            "Canva AI streamlines presentation design",
            "Perplexity AI supports source-backed research",
            "Microsoft Copilot boosts productivity",
        ],
        suggested_caption_direction="Encourage students to study smarter",
        suggested_tone="Educational",
    )
    package = ContentPackage(
        caption="Stop studying harder and start studying smarter in 2026!",
        hashtags=["#aitools", "#artificialintelligence", "#studysmart"],
        image_prompt="A clean modern carousel mockup on a student desk.",
        image_alt_text="A flat lay of a student desk with a carousel mockup.",
        content_format="carousel",
    )
    thread_id = str(uuid4())
    state = create_initial_state(thread_id, "Create an Instagram carousel.")
    state.update(
        {
            "research_results": [
                {
                    "title": "Example",
                    "url": "https://example.com/post",
                    "content": "Example research content.",
                    "score": 0.5,
                    "published_date": None,
                }
            ],
            "content_plan": plan.model_dump(mode="json"),
            "generated_content": package.model_dump(mode="json"),
            "image_path": "media/test-image.png",
            "image_url": None,
            "image_mime_type": "image/png",
            "current_step": "image_complete",
            "workflow_status": "image_completed",
        }
    )

    result = _persist_draft(factory, state)

    assert result["workflow_status"] == "completed"
    assert result["current_step"] == "completed"
    assert result["error_message"] is None
    assert result["error_code"] is None
    assert result["draft_id"]
    assert result["content_hash"]

    with factory() as session:
        draft = session.scalar(
            select(ContentDraft).where(ContentDraft.thread_id == thread_id)
        )
        assert draft is not None
        assert draft.status == "pending_approval"
        assert draft.caption == package.caption
        assert draft.hashtags == package.hashtags
        assert draft.image_path == "media/test-image.png"
        assert draft.image_url is None
        assert draft.content_format == "carousel"
        assert draft.content_hash == result["content_hash"]
        assert draft.revision_count == 1
        assert len(draft.revisions) == 1
        revision = draft.revisions[0]
        assert revision.source == "generated"
        assert revision.content_hash == result["content_hash"]
        assert revision.caption == package.caption
        assert revision.hashtags == package.hashtags
        assert revision.image_path == "media/test-image.png"
        assert revision.image_url is None

    with factory() as session:
        draft_again = session.scalar(
            select(ContentDraft).where(ContentDraft.thread_id == thread_id)
        )
        assert draft_again is not None
        assert draft_again.id == draft.id
        assert draft_again.content_hash == result["content_hash"]

    with factory() as session:
        draft_to_delete = session.scalar(
            select(ContentDraft).where(ContentDraft.thread_id == thread_id)
        )
        assert draft_to_delete is not None
        session.delete(draft_to_delete)
        session.commit()
    with factory() as session:
        remaining = session.scalar(
            select(ContentDraft).where(ContentDraft.thread_id == thread_id)
        )
        assert remaining is None
